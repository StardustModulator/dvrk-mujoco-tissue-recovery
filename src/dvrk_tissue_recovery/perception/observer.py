"""Axial disturbance estimation from measured arm kinematics and motor effort."""

from __future__ import annotations

from math import cos, dist, exp, hypot, sin, sqrt, tanh
from typing import NamedTuple

from ..contracts import CRTKObservation


# Insertion current readout, expressed as equivalent axial force.
CURRENT_STD_N = .89
# Separate allowance for uncertain friction, cable history and seal drag.
TRANSMISSION_UNCERTAINTY_N = .60


class TractionEstimate(NamedTuple):
    tension_hat_N: float
    tension_uncertainty_N: float


class GeneralizedMomentumObserver:
    """Reduced radial dynamics of a PSM pivoting about its remote center.

    The prismatic joint has unit mechanical advantage along the shaft. With
    momentum p = m v, its signed disturbance is motor effort minus nominal
    gravity, viscous and centripetal effort, minus dp/dt. Filter that balance
    *before* enforcing nonnegative traction so opposite noise excursions can cancel.

    All coefficients, including the transmission losses, are fixed nominal
    bench calibrations. Only an additive residual bias is learned, from
    open-jaw observations. Once grasping, bias and load are unidentifiable.
    The nominal estimate remains available with either adaptation setting.
    """

    def __init__(
        self,
        *,
        mass_kg: float = 0.22,
        viscous_Ns_per_m: float = 2.0,
        gravity_compensation: float = 0.98,
        time_constant_s: float = 0.010,
        bias_bound_N: float = 1.0,
        adaptive: bool = True,
    ) -> None:
        if mass_kg <= 0 or time_constant_s <= 0 or bias_bound_N < 0:
            raise ValueError("Expected positive mass and filter time and a nonnegative bias bound")
        self.mass_kg = mass_kg
        self.viscous_Ns_per_m = viscous_Ns_per_m
        self.gravity_compensation = gravity_compensation
        self.time_constant_s = time_constant_s
        self.bias_bound_N = bias_bound_N
        self.adaptive = adaptive
        self.reset()

    def reset(self) -> None:
        self._time: float | None = None
        self._momentum = 0.0
        self._radius = 0.0
        self._cable = 0.0
        self._residual = 0.0
        self._bias_N = 0.0
        self.last_nominal_tension_N: float = 0.0
        self._innovation_sq = 0.0
        self._direction = 0
        self._reversal = 0.0
        self._initial_pivot: tuple[float, float, float] | None = None

    @property
    def signed_tension_N(self) -> float:
        """Unrectified signal for regression without a positive noise bias."""
        return self._bias_N - self._residual

    def _transmission(self, travel: float | None, speed: float) -> float:
        """Nominal insertion losses in N, driven by measured travel (metres).

        The Dahl state approaches the direction of motion over 0.25 mm of
        cable take-up. A stop retains preload, while Coulomb and seal drag
        vanish. No simulator state or extra random effort enters this model.
        """
        if travel == 0.:
            return .38 * self._cable
        if travel is None:
            self._cable = 1. if speed > 0 else -1.
        else:
            direction = 1. if travel > 0 else -1.
            self._cable += (direction - self._cable) * (1 - exp(-abs(travel) / .00025))
        friction = .45 * tanh(speed / .0025)
        seal = (.27 + .09 * exp(-(speed / .008)**2)) * tanh(speed / .003)
        return .38 * self._cable + friction + seal + 3. * speed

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
            # A mid-stroke start has no measured reversal history.
            if abs(velocity) > .001:
                effort -= self._transmission(None, velocity)
            self._residual = effort
        else:
            dt = obs.timestamp - self._time
            if dt <= 0:
                raise ValueError("Expected increasing timestamps. Call reset() between episodes.")
            effort -= self._transmission(radius - self._radius, velocity)
            # Backward Euler on tau * dr/dt + r = effort - dp/dt. Using
            # momentum increments avoids dividing noisy velocities by dt.
            innovation = effort - self._residual
            self._residual += (dt * innovation - (momentum - self._momentum)) / (
                self.time_constant_s + dt
            )
            self._innovation_sq += (1 - exp(-dt / 0.08)) * (innovation**2 - self._innovation_sq)
            self._reversal *= exp(-dt / 0.12)
            if self.adaptive:
                if obs.jaw_pos >= .18:
                    # Open jaws cannot pull the strip. Track the signed offset
                    # over many current samples, bounding the correction in N.
                    gain = 1 - exp(-dt / .20)
                    bias = self._bias_N + gain * (self._residual - self._bias_N)
                    self._bias_N = max(-self.bias_bound_N, min(self.bias_bound_N, bias))
                else:
                    # Never fit away sustained traction. Slowly forget an
                    # increasingly stale free-space calibration under load.
                    self._bias_N *= exp(-dt / 3.)
        self.last_nominal_tension_N = max(0., -self._residual)
        self._radius = radius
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
        # The 0.89 N current readout noise is already in the CRTK effort.
        # Budget roughly two filtered standard deviations, inflating the
        # interval for innovation power above that nominal readout variance.
        excess = sqrt(max(0., self._innovation_sq - CURRENT_STD_N**2))
        width = hypot(self.bias_bound_N, TRANSMISSION_UNCERTAINTY_N, 1.2 * excess)
        width += 0.75 * self._reversal + min(1.0, 80.0 * drift_m)
        # Only the component opposing retraction can tension the anchored flap.
        return TractionEstimate(max(0., self.signed_tension_N), width)


DisturbanceObserver = GeneralizedMomentumObserver
