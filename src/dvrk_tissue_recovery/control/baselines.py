"""Ablation policies sharing the same sensorless observation/command interface."""
from __future__ import annotations

from collections import deque

import numpy as np
from numpy.typing import ArrayLike

from ..contracts import (
    CBFCommand, CRTKObservation, EstimatorOutput, RecoveryAction, RegimeEstimate, SafetyTier,
)
from .cbf_qp import RobustISSfCBFQP, Vector
from .safety_fsm import SafetySupervisor


class UnconstrainedController:
    """The unconstrained minimizer, with barrier values for logging only."""

    def __init__(self, qp: RobustISSfCBFQP | None = None) -> None:
        self.qp = qp if qp is not None else RobustISSfCBFQP()

    def step(self, obs: CRTKObservation, est: EstimatorOutput,
             u_nom: ArrayLike, jaw_nom: float) -> CBFCommand:
        h_force, h_strain, h_nogo = self.qp.barriers(obs, est)
        return CBFCommand(
            ee_vel_cmd=np.array(u_nom, dtype=float), jaw_pos_cmd=jaw_nom,
            cbf_active=False, slack_used=0., qp_status="optimal", solve_time_ms=0.,
            h_force=h_force, h_strain=h_strain, h_nogo=h_nogo,
            safety_tier=SafetyTier.NOMINAL, recovery_action=RecoveryAction.TRACK_POLICY,
            retry_count=0, auto_resume_locked=False,
        )


class RewindILController(UnconstrainedController):
    """Rewind the last fixed-rate policy commands on an anomaly, then hold if it persists.

    Reversal belongs to the baseline policy itself, so it uses TRACK_POLICY
    throughout and never invokes the safety supervisor or the QP solver.
    """

    def __init__(self, qp: RobustISSfCBFQP | None = None, *, rewind_steps: int = 50) -> None:
        super().__init__(qp)
        if rewind_steps < 1:
            raise ValueError("rewind_steps must be positive")
        self._history: deque[tuple[Vector, float]] = deque(maxlen=rewind_steps)
        self._rewinding = False

    def step(self, obs: CRTKObservation, est: EstimatorOutput,
             u_nom: ArrayLike, jaw_nom: float) -> CBFCommand:
        anomaly = obs.visual_edge.occluded or est.regime in (
            RegimeEstimate.SLIP, RegimeEstimate.YIELD_ONSET, RegimeEstimate.OCCLUDED,
        )
        if self._rewinding or anomaly:
            if self._history:
                velocity, jaw_nom = self._history.pop()
                u_nom = -velocity
            else:
                u_nom, jaw_nom = np.zeros(3), obs.jaw_pos
            self._rewinding = bool(self._history)
        else:
            self._history.append((np.array(u_nom, dtype=float), jaw_nom))
        return super().step(obs, est, u_nom, jaw_nom)


class CBFNoRecoveryController:
    """Velocity filter alone, without autonomous retry or stop logic."""

    def __init__(self, qp: RobustISSfCBFQP | None = None) -> None:
        self.qp = qp if qp is not None else RobustISSfCBFQP()

    def step(self, obs: CRTKObservation, est: EstimatorOutput,
             u_nom: ArrayLike, jaw_nom: float) -> CBFCommand:
        return self.qp.solve(obs, est, u_nom, jaw_nom)


class FullSafetyRecoveryController:
    """Velocity filter with the two-tier supervisor."""

    def __init__(self, qp: RobustISSfCBFQP | None = None, **options) -> None:
        self.supervisor = SafetySupervisor(qp, **options)

    def operator_reset(self) -> None:
        self.supervisor.operator_reset()

    def step(self, obs: CRTKObservation, est: EstimatorOutput,
             u_nom: ArrayLike, jaw_nom: float) -> CBFCommand:
        return self.supervisor.step(obs, est, u_nom, jaw_nom)
