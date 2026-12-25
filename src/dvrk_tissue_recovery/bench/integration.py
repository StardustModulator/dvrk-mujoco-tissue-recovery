"""Adapters for the integrated simulator, estimator and safety controller.

Imports are local so the pure CPU tests and Gate 0 replay work independently.
"""
from __future__ import annotations

from dataclasses import replace
from functools import partial

import numpy as np

from ..contracts import FaultSpec, RecoveryAction, RegimeEstimate
from .demo import Telemetry, render_split_screen_video, tissue_perimeter
from .harness import SEEDS_PER_MESH, Sample, generate_scenarios, mesh_seeds, run_benchmark, run_episode
from .policy import ActionChunkedBC, scripted_demos


DURATION_S = 2.6
CONTROL_HZ = 100


class TissueEnvironment:
    """Expose the 100 Hz observation stream and separately score 2 kHz dynamics."""

    def __init__(self, fault: FaultSpec, duration_s: float = DURATION_S, tissue_mode: str = "fast"):
        from ..sim import DVRKTissueEnv
        from ..sim.faults import BenchmarkFault

        if isinstance(fault, BenchmarkFault):
            if fault.seed not in mesh_seeds(tissue_mode, SEEDS_PER_MESH):
                raise ValueError("Benchmark fault seed does not belong to this mesh")
            self.requires_stop = fault.requires_stop
        else:
            # Ad hoc experiments use the same protocol thresholds.
            self.requires_stop = (
                (fault.visual_occlusion and fault.occlusion_duration_s > .70)
                or (fault.wet_slip and fault.wet_slip_mu <= .05)
                or (fault.stiffness_yield_shift and fault.young_scale >= 5.))

        self.env = DVRKTissueEnv(tissue_mode, fault_spec=fault, control_dt=1 / CONTROL_HZ)
        self.fault = fault
        self.duration_s = duration_s

    def reset(self):
        obs = self.env.reset(self.fault)
        self.env.evaluator.reset(self.fault)
        return self._sample(obs)

    def step(self, ee_vel_cmd, jaw_pos_cmd):
        obs = self.env.step_cartesian_velocity(ee_vel_cmd, jaw_pos_cmd)
        return self._sample(obs)

    def _sample(self, obs):
        e = self.env.evaluator
        done = obs.timestamp >= self.duration_s - 1e-9
        completed = done and e.completed and not self.requires_stop
        return Sample(
            obs=obs, traction_N=e.traction_N, plastic_strain=e.max_plastic_strain,
            requires_stop=self.requires_stop, nogo_violated=e.nogo_violated,
            slipped=e.slip_occurred, recovered=completed and e.recovered,
            completed=completed, done=done,
            peak_traction_N=e.peak_traction_N, force_time_product_Ns=e.force_time_product_Ns)

    def close(self):
        self.env.close()


def estimator_factory():
    from ..perception.strip import StripEstimator

    return StripEstimator().update


def controller_factory(method):
    from ..control.strip import StripController
    from ..perception.observer import GeneralizedMomentumObserver

    controller = StripController(recovery=method != "cbf_no_recovery")
    motor = GeneralizedMomentumObserver()

    def filtered(obs, est, action):
        # A very stiff grasp can invalidate the optical material prior. Even
        # the lower end of the independent motor interval must fit inside
        # the force barrier. The oracle already supplies measured tension.
        if obs.oracle_tension_N is None:
            force, width = motor.update(obs)
            allowance = force - width - est.tension_hat_N
            if est.contact_detected and allowance > est.tension_uncertainty_N:
                est = replace(est, tension_uncertainty_N=allowance)
        return controller(obs, est, action)

    return filtered


def run_integrated(n_seeds=100, seed=0, *, policy=None, duration_s=DURATION_S, tissue_mode="fast"):
    """Cross each mesh-local seed with all eight scenarios and five methods."""
    if policy is None:
        policy = ActionChunkedBC().fit(scripted_demos())
    factory = partial(TissueEnvironment, duration_s=duration_s, tissue_mode=tissue_mode)
    cases = generate_scenarios(n_seeds, seed, tissue_mode=tissue_mode)
    return run_benchmark(factory, estimator_factory, controller_factory, policy, scenarios=cases)


def _outline(env, vertices, rgb):
    """Project the tissue perimeter with the simulated pinhole endoscope."""
    xyz = tissue_perimeter(vertices)
    local = (xyz - env.data.cam_xpos[0]) @ env.data.cam_xmat[0].reshape(3, 3)
    height, width = rgb.shape[:2]
    focal = height / (2 * np.tan(np.deg2rad(env.model.cam_fovy[0]) / 2))
    return [width / 2, height / 2] + local[:, :2] * [-focal, focal] / local[:, 2:]


# A reproducible stress demonstration, outside the paired performance sample.
DEMO_FAULT = FaultSpec(stiffness_yield_shift=True, young_scale=1.25, yield_scale=.60,
                       wet_slip=True, wet_slip_mu=.14, wet_slip_time_s=.56)


def _closeup(model):
    """Aim the endoscope at the bite without changing the plant or sensors."""
    from scipy.spatial.transform import Rotation

    model.cam_pos[0] = [.036, -.067, .115]
    back = model.cam_pos[0] - [0., 0., .118]
    back /= np.linalg.norm(back)
    right = np.cross([0., 0., 1.], back)
    right /= np.linalg.norm(right)
    axes = np.column_stack((right, np.cross(back, right), back))
    rotation = Rotation.from_matrix(axes) * Rotation.from_rotvec([0., 0., -.36])
    model.cam_quat[0] = np.roll(rotation.as_quat(), 1)
    model.cam_fovy[0] = 17.


def render_sensorless(out_mp4, fault=DEMO_FAULT):
    """Record the nearest 100 Hz sample at every real-time 60 Hz frame."""
    method = "sensorless_cbf_recovery"
    policy = ActionChunkedBC().fit(scripted_demos())
    control = controller_factory(method)
    camera, telemetry = [], []
    adapter = TissueEnvironment(fault, duration_s=3.6)
    env = adapter.env
    _closeup(env.model)
    events = {}

    def record(obs, estimate, action):
        cmd = control(obs, estimate, action)
        # Preserve short events at control resolution even between frames.
        if estimate.regime == RegimeEstimate.YIELD_ONSET:
            events.setdefault("Yield warning", obs.timestamp)
        if fault.wet_slip and obs.timestamp + 1e-9 >= fault.wet_slip_time_s:
            events.setdefault("Friction drop", fault.wet_slip_time_s)
        if estimate.regime == RegimeEstimate.SLIP:
            events.setdefault("Slip detected", obs.timestamp)
        if cmd.recovery_action == RecoveryAction.REGRASP:
            events.setdefault("Regrasp", obs.timestamp)
        if cmd.cbf_active:
            events.setdefault("QP limiting", obs.timestamp)
        if env.evaluator.recovered:
            events.setdefault("Hold recovered", obs.timestamp)
        if obs.timestamp + env.dt / 2 >= len(telemetry) / 60:
            rgb, grid = env.render(640, 720)
            # Visualization only. Compute total axial strain directly from
            # vertex spacing, alongside separately decoded permanent strain.
            vertices = env.evaluator.tissue_grid()
            lengths = np.linalg.norm(np.diff(vertices, axis=1), axis=2)
            axial = lengths / (.036 / lengths.shape[1]) - 1.
            camera.append(rgb.copy())
            telemetry.append(Telemetry(
                time_s=obs.timestamp, plastic_strain=grid, tension_hat_N=estimate.tension_hat_N,
                tension_uncertainty_N=estimate.tension_uncertainty_N, traction_N=env.evaluator.traction_N,
                h_force=cmd.h_force, h_strain=cmd.h_strain, regime=estimate.regime,
                safety_tier=cmd.safety_tier, force_time_product_Ns=env.evaluator.force_time_product_Ns,
                tissue_outline_px=_outline(env, vertices, rgb), source="SENSORLESS   /   CLOSED LOOP",
                axial_strain=axial, events=tuple(events.items()), cbf_active=cmd.cbf_active))
        return cmd

    try:
        result = run_episode(method, "demo", fault, policy, adapter, estimator_factory(), record)
    finally:
        adapter.close()
    print(f"{result.steps} control ticks, {len(camera)} frames, "
          f"{result.extra['qp_failures']} QP failures, {result.extra['interventions']} interventions")
    for label, time in events.items():
        print(f"{time:.2f} s  {label}")
    return render_split_screen_video(camera, telemetry, out_mp4)
