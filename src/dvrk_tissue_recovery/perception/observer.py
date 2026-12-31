"""Axial disturbance estimation from measured arm kinematics and motor effort.

The insertion losses come from one of three models, chosen by `observer_mode`:

- "legacy": the v4 constants. They equal the nominal values of the matched v4
  plant, so results with that pair cannot support a claim about estimation.
- "calibrated": the v5 default. `identify_friction_from_freespace` fits every
  coefficient and scale to unloaded CRTK samples. No value here is copied from
  a simulator, and nothing here may import one.
- "mismatched": an ablation that deliberately breaks a calibrated model.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from math import cos, dist, exp, hypot, isfinite, sin, sqrt, tanh
from typing import Literal, NamedTuple

import numpy as np

from ..contracts import CRTKObservation

ObserverMode = Literal["legacy", "calibrated", "mismatched"]
OBSERVER_MODES: tuple[ObserverMode, ...] = ("legacy", "calibrated", "mismatched")

# Insertion current readout in v4, expressed as equivalent axial force.
CURRENT_STD_N = .89
# Separate allowance for uncertain friction, cable history and seal drag.
# Calibration may widen it but never narrows it.
TRANSMISSION_UNCERTAINTY_N = .60


class TractionEstimate(NamedTuple):
    tension_hat_N: float
    tension_uncertainty_N: float


class LegacyFriction:
    """v4 losses with fixed constants. Use only to reproduce v4 or as an ablation."""

    current_std_N = CURRENT_STD_N
    uncertainty_N = TRANSMISSION_UNCERTAINTY_N

    @staticmethod
    def advance(cable: float, travel: float | None, speed: float) -> float:
        """Dahl state, approaching the direction of motion over 0.25 mm of take-up."""
        if travel is None:
            return 1. if speed > 0 else -1.
        if travel == 0.:
            return cable
        direction = 1. if travel > 0 else -1.
        return cable + (direction - cable) * (1 - exp(-abs(travel) / .00025))

    @staticmethod
    def losses(cable: float, speed: float, *, moving: bool = True) -> float:
        """A stop retains preload, while Coulomb and seal drag vanish."""
        if not moving:
            return .38 * cable
        friction = .45 * tanh(speed / .0025)
        seal = (.27 + .09 * exp(-(speed / .008)**2)) * tanh(speed / .003)
        # The rigid-body balance already removes the 2 N s/m joint damping.
        return .38 * cable + friction + seal + 3. * speed


@dataclass(frozen=True)
class FrictionModel:
    """Coulomb, viscous, cable-memory and low-speed seal losses in N, all fitted.

    The Dahl state c in [-1, 1] follows the direction of travel over `takeup_m`.
    With s = tanh(v / smoothing) the loss is

        offset + preload c + coulomb s + seal exp(-|v| / seal_speed) s + viscous v.
    """

    offset_N: float
    preload_N: float
    coulomb_N: float
    seal_N: float
    viscous_Ns_per_m: float
    takeup_m: float
    smoothing_mps: float
    seal_speed_mps: float
    current_std_N: float
    uncertainty_N: float = TRANSMISSION_UNCERTAINTY_N

    def __post_init__(self) -> None:
        values = asdict(self)
        if not all(map(isfinite, values.values())):
            raise ValueError("Expected finite friction parameters")
        if min(v for k, v in values.items() if k != "offset_N") < 0:
            raise ValueError("Friction magnitudes, scales and noise must be nonnegative")
        if min(self.takeup_m, self.smoothing_mps, self.seal_speed_mps) == 0:
            raise ValueError("Friction scales must be positive")

    def advance(self, cable: float, travel: float | None, speed: float) -> float:
        if travel is None:
            return 1. if speed > 0 else -1.
        if travel == 0.:
            return cable
        direction = 1. if travel > 0 else -1.
        return cable + (direction - cable) * (1 - exp(-abs(travel) / self.takeup_m))

    def losses(self, cable: float, speed: float, *, moving: bool = True) -> float:
        direction = tanh(speed / self.smoothing_mps)
        bump = self.seal_N * exp(-abs(speed) / self.seal_speed_mps)
        return (self.offset_N + self.preload_N * cable + (self.coulomb_N + bump) * direction
                + self.viscous_Ns_per_m * speed)

    def broken(self) -> FrictionModel:
        """The wrong family with shifted parameters, still claiming its old accuracy.

        Leaves memoryless Coulomb and viscous drag at half and twice the fit.
        """
        return replace(self, offset_N=0., preload_N=0., seal_N=0.,
                       coulomb_N=self.coulomb_N / 2, viscous_Ns_per_m=self.viscous_Ns_per_m * 2)


def _rigid_efforts(obs: CRTKObservation, mass_kg: float,
                   gravity_compensation: float) -> tuple[float, float]:
    """Uncompensated gravity and (negative) centripetal effort along the shaft."""
    yaw, pitch, radius = obs.joint_pos[:3]
    yaw_rate, pitch_rate = obs.joint_vel[:2]
    cp = cos(pitch)
    gravity = mass_kg * 9.81 * (1 - gravity_compensation) * (cos(yaw) * cp)
    return gravity, -mass_kg * radius * (pitch_rate**2 + (cp * yaw_rate) ** 2)


class GeneralizedMomentumObserver:
    """Reduced radial dynamics of a PSM pivoting about its remote center.

    The prismatic joint has unit mechanical advantage along the shaft. With
    momentum p = m v, its signed disturbance is motor effort minus nominal
    gravity, viscous and centripetal effort, minus dp/dt. Filter that balance
    *before* enforcing nonnegative traction so opposite noise excursions can cancel.

    The friction model is fixed before an episode. Only an additive residual
    bias is learned online, from open-jaw observations. Once grasping, bias
    and load are unidentifiable. The nominal estimate remains available with
    either adaptation setting.

    Mass and gravity compensation are nominal rigid-body data. A fitted model
    contains all viscous drag, so `viscous_Ns_per_m` applies in legacy mode only.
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
        observer_mode: ObserverMode = "legacy",
        friction: FrictionModel | None = None,
    ) -> None:
        if observer_mode not in OBSERVER_MODES:
            raise ValueError(f"Expected observer_mode in {OBSERVER_MODES}, got {observer_mode!r}")
        if (observer_mode == "legacy") != (friction is None):
            raise ValueError("Pass a fitted friction model in every mode except legacy")
        if mass_kg <= 0 or time_constant_s <= 0 or bias_bound_N < 0:
            raise ValueError("Expected positive mass and filter time and a nonnegative bias bound")
        self.mass_kg = mass_kg
        self.observer_mode = observer_mode
        if friction is None:
            self.friction = LegacyFriction()
        else:
            self.friction = friction.broken() if observer_mode == "mismatched" else friction
            viscous_Ns_per_m = 0.
        self.current_std_N = self.friction.current_std_N
        self.transmission_uncertainty_N = self.friction.uncertainty_N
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
        """Modelled insertion losses in N, driven by measured travel (metres).

        No simulator state or extra random effort enters this model.
        """
        self._cable = self.friction.advance(self._cable, travel, speed)
        return self.friction.losses(self._cable, speed, moving=travel != 0.)

    def update(self, obs: CRTKObservation) -> TractionEstimate:
        yaw, pitch, radius = obs.joint_pos[:3]
        velocity = obs.joint_vel[2]
        cp = cos(pitch)
        shaft_z = cos(yaw) * cp
        # Subtract in the v4 order, so that legacy mode replays v4 exactly.
        gravity, radial = _rigid_efforts(obs, self.mass_kg, self.gravity_compensation)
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
        # The current readout noise is already in the CRTK effort.
        # Budget roughly two filtered standard deviations, inflating the
        # interval for innovation power above that nominal readout variance.
        excess = sqrt(max(0., self._innovation_sq - self.current_std_N**2))
        width = hypot(self.bias_bound_N, self.transmission_uncertainty_N, 1.2 * excess)
        width += 0.75 * self._reversal + min(1.0, 80.0 * drift_m)
        # Only the component opposing retraction can tension the anchored flap.
        return TractionEstimate(max(0., self.signed_tension_N), width)


DisturbanceObserver = GeneralizedMomentumObserver


# Free-space calibration. Everything below sees CRTK observations only.

SWEEP_SPEEDS_MPS = (.001, .002, .005, .010, .020)
JAW_OPEN_MIN_RAD = .18


def freespace_sweep(env, seed: int = 0, *, speeds_mps: Sequence[float] = SWEEP_SPEEDS_MPS,
                    stroke_m: float = .010, jaw_rad: float = .24) -> list[CRTKObservation]:
    """Open-jaw insertion strokes up and back at each speed, away from the vessel.

    `env` needs only `reset(seed=...)` and `step_cartesian_velocity(velocity, jaw)`,
    the commands a real arm accepts. Every stroke starts with a reversal.
    """
    obs = env.reset(seed=seed)
    run = [obs]
    for speed in speeds_mps:
        for direction in (1., -1.):
            start = run[-1].timestamp
            while run[-1].timestamp - start < stroke_m / speed - 1e-9:
                run.append(env.step_cartesian_velocity([0., 0., direction * speed], jaw_rad))
    return run


def _unloaded(run: Sequence[CRTKObservation], mass_kg: float, gravity_compensation: float):
    """Times, measured travel, midpoint speeds and effort without rigid-body terms."""
    if len(run) < 2:
        raise ValueError("Expected at least two samples per free-space run")
    if any(obs.jaw_pos < JAW_OPEN_MIN_RAD for obs in run):
        raise ValueError("Calibrate with open jaws. A closed jaw may carry a load")
    t = np.array([obs.timestamp for obs in run])
    if np.any(np.diff(t) <= 0):
        raise ValueError("Expected increasing timestamps within each run")
    speed = np.array([obs.joint_vel[2] for obs in run], dtype=float)
    travel = np.diff([obs.joint_pos[2] for obs in run])
    effort = np.array([obs.joint_effort[2] - sum(_rigid_efforts(obs, mass_kg, gravity_compensation))
                       for obs in run]) - mass_kg * np.gradient(speed, t)
    if not np.isfinite([speed, effort]).all():
        raise ValueError("Expected finite free-space samples")
    return travel, speed, effort


def _cable_history(travel: np.ndarray, takeup_m: float) -> np.ndarray:
    """The Dahl state of `FrictionModel.advance` from rest, for one run."""
    cable = np.zeros(len(travel) + 1)
    decay = np.exp(-np.abs(travel) / takeup_m)
    direction = np.sign(travel)
    for i, (d, keep) in enumerate(zip(direction, decay)):
        cable[i + 1] = d + (cable[i] - d) * keep if d else cable[i]
    return cable


def identify_friction_from_freespace(
    env_or_runs, *, seeds: Iterable[int] = (0,), mass_kg: float = .22,
    gravity_compensation: float = .98, **sweep,
) -> FrictionModel:
    """Fit every `FrictionModel` parameter to unloaded motion.

    Pass recorded runs, each a time-ordered list of open-jaw CRTK observations,
    or an environment to sweep once per seed. Only joint positions, velocities
    and motor efforts are read. Coefficients solve a nonnegative least-squares
    problem inside a search over the three scales. The readout noise comes from
    sample-to-sample differences of the residual.

    The noise and offset vary between episodes, so this describes the average
    installation. The online bias handles what remains.
    """
    from scipy.optimize import nnls

    if hasattr(env_or_runs, "step_cartesian_velocity"):
        runs = [freespace_sweep(env_or_runs, seed, **sweep) for seed in seeds]
    else:
        if sweep:
            raise TypeError(f"Recorded runs take no sweep options, got {sorted(sweep)}")
        runs = [list(run) for run in env_or_runs]
    if not runs:
        raise ValueError("Expected at least one free-space run")
    travels, speeds, efforts = zip(*(_unloaded(r, mass_kg, gravity_compensation) for r in runs))
    v, effort = np.concatenate(speeds), np.concatenate(efforts)
    path = np.concatenate(travels)
    both = -np.sum(path[path < 0]), np.sum(path[path > 0])
    if min(both) < max(both) / 2:
        # A settling transient is not a return stroke.
        raise ValueError("Expected strokes in both directions")

    histories = {}

    def fit(scales):
        takeup, smoothing, seal_speed = scales
        if takeup not in histories:
            histories[takeup] = np.concatenate([_cable_history(x, takeup) for x in travels])
        direction = np.tanh(v / smoothing)
        design = np.column_stack((
            np.ones_like(v), -np.ones_like(v), histories[takeup], direction,
            np.exp(-np.abs(v) / seal_speed) * direction, v))
        # Reduce to a small triangular system before the active-set solver.
        q, r = np.linalg.qr(design)
        coefficients, _ = nnls(r, q.T @ effort)
        return coefficients, float(np.sum((effort - design @ coefficients)**2))

    # Search several octaves around the sweep's own displacement and speeds.
    fast = np.max(np.abs(v))
    slow = fast / 2**5
    stroke = max(np.ptp(np.cumsum(x)) for x in travels)
    grids = [np.geomspace(stroke / 256, stroke / 4, 7), np.geomspace(slow / 2, fast / 2, 6),
             np.geomspace(slow, 2 * fast, 6)]
    best = None
    for _ in range(4):
        for takeup in grids[0]:
            for smoothing in grids[1]:
                for seal_speed in grids[2]:
                    if smoothing > seal_speed:
                        # The direction must resolve before the bump decays.
                        # Otherwise large, cancelling terms fit equally well.
                        continue
                    trial = (takeup, smoothing, seal_speed)
                    coefficients, sse = fit(trial)
                    if best is None or sse < best[0]:
                        best = sse, trial, coefficients
        # Halve the spacing in log space around the best point.
        steps = [(g[1] / g[0])**.5 for g in grids]
        grids = [scale * step**np.arange(-1., 2.) for scale, step in zip(best[1], steps)]
    _, (takeup, smoothing, seal_speed), (up, down, preload, coulomb, seal, viscous) = best
    model = FrictionModel(
        offset_N=float(up - down), preload_N=float(preload), coulomb_N=float(coulomb),
        seal_N=float(seal), viscous_Ns_per_m=float(viscous), takeup_m=float(takeup),
        smoothing_mps=float(smoothing), seal_speed_mps=float(seal_speed), current_std_N=0.)
    residuals = [y - _predict(model, x, s) for x, s, y in zip(travels, speeds, efforts)]
    noise = sqrt(np.mean(np.concatenate([np.diff(r) for r in residuals])**2) / 2)
    return replace(model, current_std_N=float(noise))


def _predict(model: FrictionModel, travel: np.ndarray, speed: np.ndarray) -> np.ndarray:
    cable = _cable_history(travel, model.takeup_m)
    return np.array([model.losses(c, s) for c, s in zip(cable, speed)])


def freespace_residual_N(runs: Iterable[Sequence[CRTKObservation]],
                         friction: FrictionModel | None = None, *,
                         current_std_N: float) -> float:
    """RMS unloaded force error of the observer itself, without readout noise.

    Replays each run with the online bias off, so the filtered residual is the
    traction a perfect model would report as zero. `friction=None` scores the
    v4 constants. All samples count equally.
    """
    total = noise = 0.
    n = 0
    for run in runs:
        observer = GeneralizedMomentumObserver(
            adaptive=False, friction=friction,
            observer_mode="legacy" if friction is None else "calibrated")
        gain_sq = 0.
        for i, obs in enumerate(run):
            observer.update(obs)
            if i == 0:
                gain_sq = 1.
            else:
                # Variance of the same first-order filter for white readout noise.
                dt = obs.timestamp - run[i - 1].timestamp
                a = dt / (observer.time_constant_s + dt)
                gain_sq = (1 - a)**2 * gain_sq + a**2
            total += observer.signed_tension_N**2
            noise += gain_sq * current_std_N**2
            n += 1
    if not n:
        raise ValueError("Expected at least one free-space run")
    return sqrt(max(0., total - noise) / n)
