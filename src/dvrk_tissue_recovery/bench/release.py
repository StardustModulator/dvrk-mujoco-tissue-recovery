"""Matched, tension-loaded releases on the 2 kHz fast flap."""
from __future__ import annotations

import numpy as np

from ..contracts import FaultSpec, SafetyTier
from ..control import ReleasePhase, StripController
from ..sim import DVRKTissueEnv
from ..sim.arm import require
from ..sim.evaluator import GroundTruthEvaluator
from ..sim.scene import OPEN
from .integration import estimator_factory


class _RecoilEvaluator(GroundTruthEvaluator):
    """Sample the same material point as the slip evaluator, outside control."""

    def update(self, closing, dt):
        super().update(closing, dt)
        # mj_step exposes the pre-integration position. Skip the extra forward
        # pass at control boundaries and append the final position once.
        if dt:
            self.positions.append(self.edge_position())


def _trial(policy, fault, *, two_phase):
    env = DVRKTissueEnv(fault_spec=fault)
    try:
        ev = env.evaluator = _RecoilEvaluator(env.model, env.data)
        ev.positions = []
        obs = env.reset()
        # Preload both trials identically before testing the stop under high tension.
        loader = StripController(recovery=False)
        control = StripController(recovery=True)
        estimate = estimator_factory(seed=fault.seed)
        solves = []
        for _ in range(round(1.2 / env.dt)):
            cmd = loader(obs, estimate(obs), policy.act(obs))
            require(cmd.safety_tier is SafetyTier.NOMINAL, "Stop during release preload")
            solves.extend(cmd.qp_samples or [(cmd.qp_status, cmd.solve_time_ms)])
            obs = env.step_cartesian_velocity(cmd.ee_vel_cmd, cmd.jaw_pos_cmd)
        preload = ev.traction_N
        require(ev.grasped and 2. <= preload <= 2.5 and not ev.plastic_yield_violated,
                "Expected a loaded elastic grasp")

        ev.positions.clear()
        unload_ticks = 0
        opening_force = None
        for tick in range(round(.8 / env.dt)):
            if two_phase:
                # Pulse the fault once, then keep requesting a pull through the latch.
                cmd = control(obs, estimate(obs), np.array([0., 0., -.02, .038]),
                              unrecoverable_fault=tick == 0)
                require(cmd.auto_resume_locked and cmd.safety_tier is SafetyTier.TIER2_RASE_STOP,
                        "Release did not remain latched")
                velocity, jaw = cmd.ee_vel_cmd, cmd.jaw_pos_cmd
                if cmd.release_phase is ReleasePhase.SAFE_UNLOAD:
                    require(opening_force is None and ev.grasped, "Lost grip during unload")
                    solves.extend(cmd.qp_samples or [(cmd.qp_status, cmd.solve_time_ms)])
                    unload_ticks += 1
                elif opening_force is None:
                    require(cmd.release_phase is ReleasePhase.SAFE_RELEASE_FREEZE
                            and unload_ticks and ev.traction_N < control.supervisor.release_threshold_N,
                            "Expected an unloaded release")
                    opening_force = ev.traction_N
            else:
                velocity, jaw = np.zeros(3), OPEN
                opening_force = preload
            obs = env.step_cartesian_velocity(velocity, jaw)

        require(opening_force is not None and not ev.grasped and obs.jaw_pos > .23
                and ev.min_clearance_m > 0., "Incomplete release or fixture intrusion")
        ev.positions.append(ev.edge_position())
        speeds = np.linalg.norm(np.diff(ev.positions, axis=0), axis=1) / env.physics_dt
        require(len(speeds) == round(.8 / env.physics_dt) and env.physics_dt == .0005
                and np.isfinite(speeds).all(), "Invalid recoil samples")
        return dict(preload_N=preload, opening_traction_N=opening_force,
                    unload_s=unload_ticks * env.dt, min_clearance_mm=1000 * ev.min_clearance_m,
                    peak_recoil_m_per_s=float(speeds.max()), samples=len(speeds),
                    qp_solves=len(solves), qp_failures=sum(s != "optimal" for s, _ in solves),
                    nan_count=int(np.isnan(ev.positions).sum()))
    finally:
        env.close()


def measure_release(policy):
    """Compare both protocols over the entire retreat, opening and settling window."""
    fault = FaultSpec(seed=0, stiffness_yield_shift=True, young_scale=1.10)
    immediate = _trial(policy, fault, two_phase=False)
    safe = _trial(policy, fault, two_phase=True)
    require(abs(immediate["preload_N"] - safe["preload_N"]) < 1e-8, "Mismatched preload")
    ratio = safe["peak_recoil_m_per_s"] / immediate["peak_recoil_m_per_s"]
    return dict(mesh="fast", preload_method="BC with strip controller, recovery disabled", seed=fault.seed, young_scale=fault.young_scale,
                physics_hz=2000, loading_s=1.2, window_s=.8,
                immediate=immediate, two_phase=safe, recoil_reduction_pct=100 * (1 - ratio))
