"""Explicit da Vinci 5 / oracle ablation with a sensorized jaw."""

from __future__ import annotations

from math import isfinite

from ..contracts import CRTKObservation, EstimatorOutput
from .estimator import _GraspTracker, _visibility


class SensorizedJawOracleEstimator:
    """Replace only the traction channel, keeping the grasp classifier fixed."""

    def __init__(
        self,
        *,
        rest_length_m: float = 0.036,
        yield_strain: float = 0.25,
        uncertainty_N: float = 0.01,
    ) -> None:
        if not isfinite(uncertainty_N) or uncertainty_N < 0:
            raise ValueError("Expected finite, nonnegative oracle uncertainty")
        self.uncertainty_N = uncertainty_N
        self._tracker = _GraspTracker(rest_length_m, yield_strain)

    def reset(self) -> None:
        self._tracker.reset()

    def update(self, obs: CRTKObservation) -> EstimatorOutput:
        force = obs.oracle_tension_N
        if force is None or not isfinite(force) or force < 0:
            raise ValueError("The da Vinci 5 ablation requires a nonnegative, finite oracle_tension_N")
        return self._tracker.update(obs, force, self.uncertainty_N, _visibility(obs))

    __call__ = update
