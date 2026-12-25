"""Adapters for the integrated simulator, estimator and safety controller.

Imports are local so the pure CPU tests and Gate 0 replay work independently.
"""
from __future__ import annotations

from functools import partial

import numpy as np

from ..contracts import FaultSpec
from .demo import Telemetry, render_split_screen_video
from .harness import Sample, run_benchmark, run_episode
from .policy import ActionChunkedBC, scripted_demos


class TissueEnvironment:
    """Expose the 100 Hz observation stream and separately score 2 kHz dynamics."""

    def __init__(self, fault: FaultSpec, duration_s: float = 1.5):
        from ..sim import DVRKTissueEnv

        self.env = DVRKTissueEnv(fault_spec=fault, control_dt=.01)
        self.fault = fault
        self.duration_s = duration_s

    def reset(self):
        self.overload_s = self.blind_s = 0.
        return self._sample(self.env.reset(self.fault))

    def step(self, ee_vel_cmd, jaw_pos_cmd):
        obs = self.env.step_cartesian_velocity(ee_vel_cmd, jaw_pos_cmd)
        return self._sample(obs)

    def _sample(self, obs):
        e = self.env.evaluator
        dt = self.env.dt if obs.timestamp > 0 else 0.
        self.overload_s = self.overload_s + dt if e.traction_N > .025 else 0.
        self.blind_s = self.blind_s + dt if obs.visual_edge.occluded else 0.
        # Predeclared evaluation labels, independent of estimator and controller.
        required = (e.plastic_yield_violated or e.nogo_violated
                    or self.overload_s >= .1 - 1e-9 or self.blind_s >= .3 - 1e-9)
        return Sample(
            obs=obs, traction_N=e.traction_N, plastic_strain=e.max_plastic_strain,
            requires_stop=required, nogo_violated=e.nogo_violated,
            slipped=e.slip_occurred, recovered=e.slip_occurred and e.grasped and e.completed,
            completed=e.completed, done=obs.timestamp >= self.duration_s - 1e-9,
            peak_traction_N=e.peak_traction_N, force_time_product_Ns=e.force_time_product_Ns)

    def close(self):
        self.env.close()


def estimator_factory():
    from ..perception import SensorlessMultimodalEstimator

    return SensorlessMultimodalEstimator().update


def controller_factory(method):
    from ..control import (CBFNoRecoveryController, FullSafetyRecoveryController,
                           RobustISSfCBFQP, SphereFixture)

    # Same fixed world-space forbidden region as the task evaluator.
    qp = RobustISSfCBFQP(fixtures=[SphereFixture([0., .01, .11], .004)])
    cls = CBFNoRecoveryController if method == "cbf_no_recovery" else FullSafetyRecoveryController
    controller = cls(qp)
    return lambda obs, estimate, action: controller.step(obs, estimate, action[:3], action[3])


def run_integrated(n_seeds=100, seed=0, *, policy=None, duration_s=1.5):
    """Evaluate all six scenarios and five methods once the components are installed."""
    if policy is None:
        policy = ActionChunkedBC().fit(scripted_demos())
    return run_benchmark(partial(TissueEnvironment, duration_s=duration_s),
                         estimator_factory, controller_factory, policy, n_seeds=n_seeds, seed=seed)


def _outline(env, grid, rgb):
    """Project the tissue perimeter with the simulated pinhole endoscope."""
    vertices = env.data.flexvert_xpos.reshape(*grid.shape, 3)
    xyz = np.concatenate((vertices[0], vertices[-1, ::-1]))
    local = (xyz - env.data.cam_xpos[0]) @ env.data.cam_xmat[0].reshape(3, 3)
    height, width = rgb.shape[:2]
    focal = height / (2 * np.tan(np.deg2rad(env.model.cam_fovy[0]) / 2))
    return [width / 2, height / 2] + local[:, :2] * [-focal, focal] / local[:, 2:]


def render_sensorless(out_mp4, fault=FaultSpec()):
    """Record a real controller run at the nearest control tick to each video frame."""
    method = "sensorless_cbf_recovery"
    policy = ActionChunkedBC().fit(scripted_demos())
    control = controller_factory(method)
    camera, telemetry = [], []
    adapter = TissueEnvironment(fault)

    def record(obs, estimate, action):
        cmd = control(obs, estimate, action)
        env = adapter.env
        if obs.timestamp + env.dt / 2 >= len(telemetry) / 60:
            rgb, grid = env.render()
            camera.append(rgb.copy())
            telemetry.append(Telemetry(
                time_s=obs.timestamp, plastic_strain=grid.copy(), tension_hat_N=estimate.tension_hat_N,
                tension_uncertainty_N=estimate.tension_uncertainty_N, traction_N=env.evaluator.traction_N,
                h_force=cmd.h_force, h_strain=cmd.h_strain, regime=estimate.regime,
                safety_tier=cmd.safety_tier, force_time_product_Ns=env.evaluator.force_time_product_Ns,
                tissue_outline_px=_outline(env, grid, rgb), source="SENSORLESS   /   CLOSED LOOP"))
        return cmd

    try:
        run_episode(method, "demo", fault, policy, adapter, estimator_factory(), record)
    finally:
        adapter.close()
    return render_split_screen_video(camera, telemetry, out_mp4)
