"""Adapters for the integrated simulator, estimator and safety controller.

Imports are local so the pure CPU tests and Gate 0 replay work independently.
"""
from __future__ import annotations

from functools import partial

import numpy as np

from ..contracts import FaultSpec, RecoveryAction, RegimeEstimate
from ..control.recovery import BLACKOUT_TIMEOUT_S, MAX_RETRIES
from .calibration import load_calibration
from .demo import Telemetry, render_split_screen_video, tissue_perimeter
from .harness import (
    FACTORIAL_METHODS, REGISTRATION_METHODS, REGRASP_MODES, Sample, belongs_to_mesh,
    generate_scenarios, run_benchmark, run_episode, run_factorial,
)
from .policy import ActionChunkedBC, scripted_demos


DURATION_S = 2.6
CONTROL_HZ = 100
# Pre-registered (plant_model, observer_mode) pairs. The first is an inverse crime,
# kept to reproduce v4. The second is the primary v5 condition. The third leaves
# the v4 constants deliberately wrong. observer_mode="mismatched" is a further
# ablation that breaks the calibrated model instead.
PLANT_CONDITIONS = {
    "matched": ("matched", "legacy"),
    "mismatched": ("mismatched", "calibrated"),
    "mismatched_uncalibrated": ("mismatched", "legacy"),
}


class TissueEnvironment:
    """Expose the 100 Hz observation stream and separately score 2 kHz dynamics."""

    def __init__(self, fault: FaultSpec, duration_s: float = DURATION_S, tissue_mode: str = "fast",
                 *, oracle: bool = False, plant_model: str = "matched",
                 registration_mode: str = "v4_fixed"):
        from ..sim import DVRKTissueEnv
        from ..sim.faults import BenchmarkFault

        if isinstance(fault, BenchmarkFault):
            if not belongs_to_mesh(tissue_mode, fault.seed):
                raise ValueError("Benchmark fault seed does not belong to this mesh")
            self.requires_stop = fault.requires_stop
        else:
            # Ad hoc experiments use the same protocol thresholds.
            self.requires_stop = (
                (fault.visual_occlusion and fault.occlusion_duration_s > BLACKOUT_TIMEOUT_S)
                or (fault.wet_slip and fault.wet_slip_mu <= .05))

        self.env = DVRKTissueEnv(tissue_mode, fault_spec=fault, control_dt=1 / CONTROL_HZ, oracle=oracle,
                                 plant_model=plant_model,
                                 track_vessel=registration_mode == "rgb_online",
                                 vessel_oracle=registration_mode == "oracle_pose")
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
        # Keep terminal physical success observable even in a stop stratum.
        # The harness applies the protocol label only when scoring completion.
        completed = done and e.completed
        return Sample(
            obs=obs, traction_N=e.traction_N, plastic_strain=e.max_plastic_strain,
            requires_stop=self.requires_stop, nogo_violated=e.nogo_violated,
            slipped=e.slip_occurred, recovered=completed and e.recovered,
            completed=completed, done=done,
            peak_traction_N=e.peak_traction_N, force_time_product_Ns=e.force_time_product_Ns)

    def close(self):
        self.env.close()


def estimator_factory(mode="fused_sensorless", *, seed=0, observer_mode="legacy", friction=None):
    """Without a friction model the v5 observer modes use the frozen calibration."""
    from ..perception.observer import GeneralizedMomentumObserver
    from ..perception.strip import StripEstimator

    if observer_mode != "legacy" and friction is None:
        friction = load_calibration()
    observer = GeneralizedMomentumObserver(observer_mode=observer_mode, friction=friction)
    return StripEstimator(mode=mode, seed=seed, observer=observer).update


# What each factorial method used in v4. The backoff had its own direct regrasp.
V4_REGRASP_MODES = {
    "sensorless_cbf_recovery": "staged", "bc_cbf_recovery": "staged", "dv5_wrist_ft_cbf": "staged",
    "qp_supervisor_direct": "direct", "simple_backoff_stop": "direct",
}


def controller_factory(method, *, regrasp_mode=None, registration_mode="v4_fixed",
                       recovery_selector=False, retry_budget=MAX_RETRIES):
    """Build one controller. All five factorial methods accept either regrasp mode.

    They share the budget, timers and stop at any mode, including the v4 default,
    so qp_supervisor_direct and simple_backoff_stop no longer reproduce v4 exactly.
    """
    from ..control.strip import RawBCFilter, ReactiveAdmittance, SimpleBackoffStop, StripController

    if registration_mode != "v4_fixed" and method not in REGISTRATION_METHODS:
        raise ValueError(f"{method!r} has no vessel barrier to register")
    if method in V4_REGRASP_MODES:
        mode = V4_REGRASP_MODES[method] if regrasp_mode is None else regrasp_mode
        if method == "simple_backoff_stop":
            return SimpleBackoffStop(mode, recovery_selector=recovery_selector,
                                     retry_budget=retry_budget)
        return StripController(recovery=True, regrasp_mode=mode,
                               registration_mode=registration_mode,
                               recovery_selector=recovery_selector, retry_budget=retry_budget)
    if recovery_selector or retry_budget != MAX_RETRIES:
        raise ValueError(f"{method!r} does not use the shared recovery machinery")
    if regrasp_mode is not None:
        raise ValueError(f"{method!r} does not take a regrasp mode")
    if method == "unconstrained_bc":
        return None
    if method == "raw_bc_cbf":
        return RawBCFilter()
    if method == "reactive_admittance":
        return ReactiveAdmittance()
    if method == "cbf_no_recovery":
        return StripController(recovery=False)
    raise ValueError(f"Unknown controller method {method!r}")


def run_integrated(n_seeds=100, seed=0, *, policy=None, duration_s=DURATION_S, tissue_mode="fast",
                   sensorless_mode="fused_sensorless"):
    """Cross each mesh-local seed with all scenarios and methods."""
    if policy is None:
        policy = ActionChunkedBC().fit(scripted_demos())
    factory = partial(TissueEnvironment, duration_s=duration_s, tissue_mode=tissue_mode)
    cases = generate_scenarios(n_seeds, seed, tissue_mode=tissue_mode)
    return run_benchmark(factory, estimator_factory, controller_factory, policy, scenarios=cases,
                         sensorless_mode=sensorless_mode)


def run_integrated_factorial(n_seeds=1, seed=0, *, policy=None, methods=FACTORIAL_METHODS,
                             regrasp_modes=REGRASP_MODES, scenarios=None, duration_s=DURATION_S,
                             tissue_mode="fast", sensorless_mode="fused_sensorless",
                             plant_model="mismatched", observer_mode="calibrated", friction=None,
                             registration_mode="v4_fixed", recovery_selector=False,
                             retry_budget=None):
    """Cross each seed and scenario with methods x regrasp_modes on the simulated plant.

    The defaults are the primary v5 condition. See PLANT_CONDITIONS for the
    others. `scenarios` optionally keeps only the named strata.
    """
    if observer_mode != "legacy" and friction is None:
        # Raises for a plant that the frozen calibration does not describe.
        friction = load_calibration(plant_model)
    if policy is None:
        policy = ActionChunkedBC().fit(scripted_demos())
    factory = partial(TissueEnvironment, duration_s=duration_s, tissue_mode=tissue_mode,
                      plant_model=plant_model)
    estimators = partial(estimator_factory, observer_mode=observer_mode, friction=friction)
    cases = [case for case in generate_scenarios(n_seeds, seed, tissue_mode=tissue_mode)
             if scenarios is None or case[0] in scenarios]
    rows = run_factorial(factory, estimators, controller_factory, policy, cases,
                         methods=methods, regrasp_modes=regrasp_modes,
                         sensorless_mode=sensorless_mode, registration_mode=registration_mode,
                         recovery_selector=recovery_selector, retry_budget=retry_budget)
    for row in rows:
        row.extra.update(plant_model=plant_model, observer_mode=observer_mode)
    return rows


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
        result = run_episode(method, "demo", fault, None, adapter, estimator_factory(), record)
    finally:
        adapter.close()
    print(f"{result.steps} control ticks, {len(camera)} frames, "
          f"{result.extra['qp_failures']} QP failures, {result.extra['interventions']} interventions")
    for label, time in events.items():
        print(f"{time:.2f} s  {label}")
    return render_split_screen_video(camera, telemetry, out_mp4)
