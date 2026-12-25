"""Axial disturbance estimation from measured arm kinematics and motor effort."""

from __future__ import annotations

from math import cos, dist, exp, hypot, sin, sqrt
from typing import NamedTuple

from ..contracts import CRTKObservation


class TractionEstimate(NamedTuple):
    tension_hat_N: float
    tension_uncertainty_N: float


class GeneralizedMomentumObserver:
    """Reduced radial dynamics of a PSM pivoting about its remote center.

    The prismatic joint has unit mechanical advantage along the shaft. With
    momentum p = m v, its signed disturbance is motor effort minus nominal
    gravity, viscous and centripetal effort, minus dp/dt. Filter that balance
    *before* taking the magnitude so opposite noise excursions can cancel.

    Defaults approximate the inverted, gravity-compensated bench with a small
    compensation error. A sustained motor bias is indistinguishable from load
    on this channel. The uncertainty floor budgets for that ambiguity.
    """

    def __init__(
        self,
        *,
        mass_kg: float = 0.22,
        viscous_Ns_per_m: float = 2.0,
        gravity_compensation: float = 0.98,
        time_constant_s: float = 0.025,
        bias_bound_N: float = 1.5,
    ) -> None:
        if mass_kg <= 0 or time_constant_s <= 0 or bias_bound_N < 0:
            raise ValueError("Expected positive mass and filter time and a nonnegative bias bound")
        self.mass_kg = mass_kg
        self.viscous_Ns_per_m = viscous_Ns_per_m
        self.gravity_compensation = gravity_compensation
        self.time_constant_s = time_constant_s
        self.bias_bound_N = bias_bound_N
        self.reset()

    def reset(self) -> None:
        self._time: float | None = None
        self._momentum = 0.0
        self._residual = 0.0
        self._innovation_sq = 0.0
        self._direction = 0
        self._reversal = 0.0
        self._initial_pivot: tuple[float, float, float] | None = None

    def update(self, obs: CRTKObservation) -> TractionEstimate:
        yaw, pitch, radius = obs.joint_pos[:3]
        yaw_rate, pitch_rate, velocity = obs.joint_vel[:3]
        cp = cos(pitch)
        shaft_z = cos(yaw) * cp
        gravity = self.mass_kg * 9.81 * (1 - self.gravity_compensation) * shaft_z
        radial = -self.mass_kg * radius * (pitch_rate**2 + (cp * yaw_rate) ** 2)
        effort = float(obs.joint_effort[2] - gravity - radial - self.viscous_Ns_per_m * velocity)
        momentum = float(self.mass_kg * velocity)

        if self._time is None:
            self._residual = effort
        else:
            dt = obs.timestamp - self._time
            if dt <= 0:
                raise ValueError("Expected increasing timestamps. Call reset() between episodes.")
            # Backward Euler on tau * dr/dt + r = effort - dp/dt. Using
            # momentum increments avoids dividing noisy velocities by dt.
            innovation = effort - self._residual
            self._residual += (dt * innovation - (momentum - self._momentum)) / (
                self.time_constant_s + dt
            )
            self._innovation_sq += (1 - exp(-dt / 0.08)) * (innovation**2 - self._innovation_sq)
            self._reversal *= exp(-dt / 0.12)
        self._time = obs.timestamp
        self._momentum = momentum

        # Remember direction through a stop, ignoring sub-mm/s encoder jitter.
        if abs(velocity) > 0.001:
            direction = 1 if velocity > 0 else -1
            if self._direction and direction != self._direction:
                self._reversal = 1.0
            self._direction = direction

        # Subtract nominal shaft motion from the measured world tip position.
        # Changes in the inferred pivot indicate drift or kinematic mismatch.
        x, y, z = obs.ee_pose[:3, 3]
        pivot = (x - radius * sin(yaw) * cp, y + radius * sin(pitch), z - radius * shaft_z)
        if self._initial_pivot is None:
            self._initial_pivot = pivot
        drift_m = dist(pivot, self._initial_pivot)
        width = hypot(self.bias_bound_N, 1.5 * sqrt(self._innovation_sq))
        width += 0.75 * self._reversal + min(1.0, 80.0 * drift_m)
        return TractionEstimate(abs(self._residual), width)


DisturbanceObserver = GeneralizedMomentumObserver
