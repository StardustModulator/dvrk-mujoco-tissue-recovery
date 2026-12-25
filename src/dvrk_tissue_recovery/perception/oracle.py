"""Explicit da Vinci 5 / oracle ablation with a sensorized jaw."""

from __future__ import annotations

from math import isfinite

import numpy as np

from ..contracts import CRTKObservation, EstimatorOutput
from .estimator import _GraspTracker, _visibility


class SensorizedJawOracleEstimator:
    """Read direct jaw traction while retaining the shared grasp classifier.

    Standalone readings are treated as already instrumented by default.
    The simulator's oracle_dv5 mode supplies 0.01 N RMS transducer noise.
    """

    def __init__(
        self,
        *,
        rest_length_m: float = 0.036,
        yield_strain: float = 0.25,
        uncertainty_N: float = 0.01,
        noise_std_N: float = 0.,
        seed: int = 0,
    ) -> None:
        if not isfinite(uncertainty_N) or uncertainty_N < 0:
            raise ValueError("Expected finite, nonnegative oracle uncertainty")
        if not isfinite(noise_std_N) or noise_std_N < 0:
            raise ValueError("Expected a finite, nonnegative jaw noise standard deviation")
        self.noise_std_N = noise_std_N
        self.seed = seed
        self.uncertainty_N = uncertainty_N
        self._tracker = _GraspTracker(rest_length_m, yield_strain)
        self.reset()

    def reset(self) -> None:
        self._tracker.reset()
        self._rng = np.random.default_rng(self.seed)

    def update(self, obs: CRTKObservation) -> EstimatorOutput:
        force = obs.oracle_tension_N
        if force is None or not isfinite(force) or force < 0:
            raise ValueError("The da Vinci 5 ablation requires a nonnegative, finite oracle_tension_N")
        # Directly supplied instrument readings need no additional noise.
        # The simulated DV5 mode transduces the clean jaw resultant here.
        if self.noise_std_N:
            force = max(0., force + self._rng.normal(0., self.noise_std_N))
        return self._tracker.update(obs, force, self.uncertainty_N, _visibility(obs))

    __call__ = update
