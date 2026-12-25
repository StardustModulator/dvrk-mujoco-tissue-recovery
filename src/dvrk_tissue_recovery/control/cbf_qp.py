"""Velocity-level robust ISSf-CBF filter for the simulated Cartesian tip."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from math import inf, isfinite, sqrt
from time import perf_counter_ns
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..contracts import CBFCommand, CRTKObservation, EstimatorOutput, RecoveryAction, SafetyTier

Vector = NDArray[np.float64]
_TOL = 1e-12
# Six box rows, three fixed barrier/slack rows, then one row per fixture.
_STRAIN, _FORCE, _SLACK, _FIRST_FIXTURE = 6, 7, 8, 9


class ReleasePhase(str, Enum):
    SAFE_UNLOAD = "safe_unload"
    SAFE_RELEASE_FREEZE = "safe_release_freeze"


@dataclass(frozen=True)
class QPResult(CBFCommand):
    """Per-command activity flags for computing rates over control ticks."""

    K_eff: float = 0.
    tension_uncertainty_N: float = 0.
    release_phase: ReleasePhase | None = None


def _vector(value: ArrayLike) -> Vector:
    v = np.asarray(value, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("Expected a finite Cartesian vector")
    return v


def _unit(value: ArrayLike) -> Vector:
    v = _vector(value)
    length = np.linalg.norm(v)
    if not 0 < length < inf:
        raise ValueError("Expected a nonzero direction")
    return v / length


class Fixture(Protocol):
    def barrier(self, position: Vector) -> tuple[float, Vector]:
        """Return signed clearance in metres and its outward unit gradient."""


class PlaneFixture:
    """Keep the tip in the half-space unit(normal) · x >= offset_m."""

    def __init__(self, normal: ArrayLike, offset_m: float) -> None:
        self.normal = _unit(normal)
        if not isfinite(offset_m):
            raise ValueError("Invalid plane offset")
        self.offset_m = offset_m

    def barrier(self, position: Vector) -> tuple[float, Vector]:
        return float(self.normal @ position - self.offset_m), self.normal


class SphereFixture:
    """Exclude the interior of a sphere."""

    def __init__(self, center: ArrayLike, radius_m: float) -> None:
        self.center = _vector(center).copy()
        if not 0 < radius_m < inf:
            raise ValueError("Invalid radius")
        self.radius_m = radius_m
        self._escape = np.array([1., 0., 0.])

    def barrier(self, position: Vector) -> tuple[float, Vector]:
        r = position - self.center
        distance = float(np.linalg.norm(r))
        return distance - self.radius_m, r / distance if distance else self._escape


class CylinderFixture(SphereFixture):
    """Exclude an infinite cylinder through center, parallel to axis."""

    def __init__(self, center: ArrayLike, axis: ArrayLike, radius_m: float) -> None:
        super().__init__(center, radius_m)
        self.axis = _unit(axis)
        basis = np.eye(3)[np.argmin(abs(self.axis))]
        self._escape = _unit(np.cross(self.axis, basis))

    def barrier(self, position: Vector) -> tuple[float, Vector]:
        r = position - self.center
        radial = r - (self.axis @ r) * self.axis
        distance = float(np.linalg.norm(radial))
        normal = radial / distance if distance > _TOL else self._escape
        return distance - self.radius_m, normal


class CapsuleFixture(CylinderFixture):
    """Exclude the radius around a finite segment, including spherical caps."""

    def __init__(self, start: ArrayLike, end: ArrayLike, radius_m: float) -> None:
        a, b = _vector(start), _vector(end)
        super().__init__((a + b) / 2., b - a, radius_m)
        self.half_length_m = float(np.linalg.norm(b - a)) / 2.

    def barrier(self, position: Vector) -> tuple[float, Vector]:
        r = position - self.center
        along = max(-self.half_length_m, min(self.half_length_m, self.axis @ r))
        delta = r - along * self.axis
        distance = float(np.linalg.norm(delta))
        return distance - self.radius_m, delta / distance if distance > _TOL else self._escape


def _project(
    target: Vector, A: Vector, b: Vector, order: tuple[int, ...]
) -> tuple[Vector, tuple[int, ...]]:
    """Euclidean projection onto A z <= b by incremental active sets.

    When adding a violated row, the new minimum must lie on its boundary
    (by convexity). Pin that equality, then re-solve the preceding rows in
    the remaining tangent space. Each recursion removes one dimension.
    """
    def visit(center: Vector, tangent: Vector, end: int, pinned: tuple[int, ...]):
        z, active = center, pinned
        for j in range(end):
            i = order[j]
            row = A[i]
            if row @ z <= b[i] + _TOL:
                continue
            # Reproject to suppress roundoff for nearly parallel active rows.
            direction = tangent @ (tangent @ row)
            norm2 = direction @ direction
            if len(pinned) == len(target) or norm2 < 1e-24:
                raise ArithmeticError("Conflicting half-spaces")
            boundary = center - direction * ((row @ center - b[i]) / norm2)
            subspace = tangent - np.outer(direction, direction) / norm2
            z, active = visit(boundary, subspace, j, pinned + (i,))
        return z, active

    point, active = visit(target, np.eye(len(target)), len(order), ())
    if not np.isfinite(point).all() or np.any(A @ point > b + 1e-10):
        raise ArithmeticError("Invalid projection")
    return point, active


class RobustISSfCBFQP:
    """Filter a policy or admittance velocity using only observations and estimates.

    Solve for the actual mount-relative command u. The objective tracks
    u_nom in world axes, where v = u + v_mount. For unit pull axis a and
    stiffness K [N/m], F_dot = K a·v and strain_dot = a·v / rest_length_m.
    With h_force = F_max - F_hat(t) - Delta_F(t), the force row is

        K a·v <= alpha_force h_force - issf_gain ||K a||² + delta.

    The squared Lie derivative term reserves margin for velocity disturbances.
    Strain and signed fixture distances have independent, hard rate bounds.
    For the supplied convex distance functions, starting outside a fixture
    and integrating the command for dt <= 1/alpha_nogo keeps the tip outside.

    A positive fixture_dt_s adds a sampled clearance check for a lagging
    servo. registration_m bounds fixture translation along each world axis.
    The two-tick drift allowance models tracking lag. h_nogo still reports
    nominal geometric clearance.

    Defaults are simulation parameters for a 36 mm strip pulled downwards.
    Supply K_eff per solve when a changing stiffness estimate is available.
    """

    def __init__(
        self, *, pull_axis: ArrayLike = (0., 0., -1.), F_max: float = 0.025,
        eps_max: float = 0.32, K_eff: float = 2., rest_length_m: float = 0.036,
        v_max: float = 0.04, w_slack: float = 1e4, issf_gain: float = 1e-4,
        alpha_force: float = 20., alpha_strain: float = 20., alpha_nogo: float = 20.,
        fixtures: Sequence[Fixture] = (), strain_reserve_m: float = 0.,
        nogo_reserve_m: float = 0., fixture_dt_s: float = 0.,
        registration_m: ArrayLike = (0., 0., 0.),
    ) -> None:
        if not all(0 < x < inf for x in (F_max, eps_max, rest_length_m, v_max,
                                          w_slack, alpha_force, alpha_strain, alpha_nogo)):
            raise ValueError("Limits, weights and barrier rates must be finite and positive")
        if not (0 <= K_eff < inf and 0 <= issf_gain < inf):
            raise ValueError("Stiffness and ISSf gain must be finite and nonnegative")
        self.pull_axis = _unit(pull_axis)
        self.F_max, self.eps_max, self.K_eff = F_max, eps_max, K_eff
        self.v_max, self.rest_length_m = v_max, rest_length_m
        self.alpha_force, self.alpha_strain, self.alpha_nogo = alpha_force, alpha_strain, alpha_nogo
        if not (0 <= strain_reserve_m < eps_max * rest_length_m and 0 <= nogo_reserve_m < inf):
            raise ValueError("Invalid tracking reserve")
        self.strain_reserve_m = strain_reserve_m
        self.nogo_reserve_m = nogo_reserve_m
        self.registration_m = _vector(registration_m).copy()
        if not 0 <= fixture_dt_s < inf or np.any(self.registration_m < 0):
            raise ValueError("Invalid fixture sample period or registration bounds")
        self.fixture_dt_s = fixture_dt_s
        self.issf_gain = issf_gain
        self.fixtures = tuple(fixtures)

        # z = [u, sqrt(2 w_slack) delta] turns the objective into half
        # the squared distance to [u_nom - v_mount, 0]. Only force can use slack.
        self._A = np.zeros((_FIRST_FIXTURE + len(self.fixtures), 4))
        self._b = np.full(len(self._A), v_max, dtype=float)
        # Budget the projection tolerance inside the box, so even a one-ulp
        # roundoff at a corner needs no subsequent velocity clipping.
        self._b[:6] = max(0., v_max - _TOL)
        self._A[:3, :3], self._A[3:6, :3] = np.eye(3), -np.eye(3)
        self._A[_STRAIN, :3] = self.pull_axis
        self._A[_FORCE, 3] = -1 / sqrt(2 * w_slack)
        self._A[_SLACK, 3], self._b[_SLACK] = -1., 0.
        self._order = tuple(range(len(self._A)))

    def barriers(self, obs: CRTKObservation, est: EstimatorOutput) -> tuple[float, float, float]:
        """Measure barriers and update the fixture rows. An empty set has +inf clearance."""
        position = _vector(obs.ee_pose[:3, 3])
        h_force = self.F_max - (est.tension_hat_N + est.tension_uncertainty_N)
        h_strain = self.eps_max - est.strain_hat
        if est.tension_uncertainty_N < 0 or not (isfinite(h_force) and isfinite(h_strain)):
            raise ValueError("Invalid estimate")
        h_nogo = inf
        for i, fixture in enumerate(self.fixtures, _FIRST_FIXTURE):
            h, normal = fixture.barrier(position)
            if not isfinite(h):
                raise ValueError("Invalid clearance")
            h_nogo = min(h_nogo, h)
            normal = _vector(normal)
            self._A[i, :3] = -normal
            self._b[i] = self.alpha_nogo * (h - self.nogo_reserve_m)
            if self.fixture_dt_s:
                # A convex fixture's tangent plane bounds clearance from
                # below. Budget axis-wise registration error and continued
                # approach during one sample plus one servo ramp. Require
                # the next commanded step to stay outside that plane.
                dt = self.fixture_dt_s
                closing = max(0., -normal @ _vector(obs.ee_vel[:3]))
                available = h - abs(normal) @ self.registration_m - 2 * dt * closing
                self._b[i] = min(self._b[i], available / dt)
        return h_force, h_strain, h_nogo

    def stiffness(self, est: EstimatorOutput, override: float | None) -> float:
        """An explicit per-step value takes precedence over the sensor estimate."""
        if override is not None:
            return override
        return est.K_hat_N_per_m or self.K_eff

    def _backoff(self, mount: Vector) -> Vector:
        """Damp the axial retreat to respect all fixtures, or hold if blocked."""
        u = -0.25 * self.v_max * self.pull_axis - mount
        if np.max(abs(u)) > self.v_max:
            u = np.clip(u, -self.v_max, self.v_max)
        scale = 1.
        for row, bound in zip(self._A[_FIRST_FIXTURE:, :3], self._b[_FIRST_FIXTURE:]):
            approach = row @ u
            if bound < 0:
                # Already inside a fixture. Seek an exit within the velocity box.
                hard = np.r_[:6, _FIRST_FIXTURE:len(self._A)]
                return _project(u, self._A[hard, :3], self._b[hard], tuple(range(len(hard))))[0]
            if approach > bound:
                scale = min(scale, bound / approach)
        return u * scale

    def solve(
        self, obs: CRTKObservation, est: EstimatorOutput, u_nom: ArrayLike,
        jaw_nom: float, *, K_eff: float | None = None, v_mount: ArrayLike = (0., 0., 0.),
    ) -> QPResult:
        """Return the optimum or an explicitly marked bounded fallback."""
        start = perf_counter_ns()
        status, slack = "fallback_damped_backoff", 0.
        force = strain = nogo = box = False
        h_force = h_strain = h_nogo = 0.
        k = self.stiffness(est, K_eff)
        jaw = obs.jaw_pos if isfinite(obs.jaw_pos) else 0.
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                h_force, h_strain, h_nogo = self.barriers(obs, est)
                if not (0 <= k < inf and isfinite(jaw_nom)):
                    raise ValueError("Invalid stiffness or jaw command")
                jaw = jaw_nom
                mount = _vector(v_mount)
                target = np.empty(4)
                target[:3], target[3] = _vector(u_nom) - mount, 0.
                self._b[_STRAIN] = self.alpha_strain * (
                    self.rest_length_m * h_strain - self.strain_reserve_m)
                self._A[_FORCE, :3] = k * self.pull_axis
                self._b[_FORCE] = self.alpha_force * h_force - self.issf_gain * k**2
                # Move the known drift in each world-frame Lie derivative
                # to its RHS. The slew box acts directly on the command.
                self._b[_STRAIN:] -= self._A[_STRAIN:, :3] @ mount
                if not np.isfinite(self._b).all():
                    raise ArithmeticError("Non-finite barrier rate")
                try:
                    z, rows = _project(target, self._A, self._b, self._order)
                except (ArithmeticError, np.linalg.LinAlgError):
                    u = self._backoff(mount)
                    slack = max(0., float(self._A[_FORCE, :3] @ u - self._b[_FORCE]))
                else:
                    # Warm start by enforcing the previous optimum's active rows first.
                    self._order = rows + tuple(i for i in self._order if i not in rows)
                    u = z[:3]
                    slack = max(0., float(-self._A[_FORCE, 3] * z[3]))
                    # Include coincident tight barriers even if only one
                    # was pinned. Neither a box row nor delta >= 0 is a CBF.
                    tight = np.abs(self._A @ z - self._b) <= 1e-10
                    force, strain = bool(tight[_FORCE]), bool(tight[_STRAIN])
                    nogo = bool(tight[_FIRST_FIXTURE:].any())
                    box = bool(tight[:6].any())
                    status = "optimal"
        except (ArithmeticError, ValueError, np.linalg.LinAlgError):
            # Invalid inputs or even the hard fixtures and box are incompatible.
            u = np.zeros(3)
            status = "fallback_damped_backoff"

        return QPResult(
            ee_vel_cmd=u, jaw_pos_cmd=jaw, cbf_active=force or strain or nogo, slack_used=slack,
            force_barrier_active=force, strain_barrier_active=strain,
            nogo_barrier_active=nogo, velocity_box_active=box, K_eff=k if 0 <= k < inf else 0.,
            tension_uncertainty_N=(est.tension_uncertainty_N
                                   if 0 <= est.tension_uncertainty_N < inf else 0.),
            qp_status=status, solve_time_ms=(perf_counter_ns() - start) * 1e-6,
            h_force=h_force, h_strain=h_strain, h_nogo=h_nogo,
            safety_tier=SafetyTier.NOMINAL, recovery_action=RecoveryAction.TRACK_POLICY,
            retry_count=0, auto_resume_locked=False,
        )
