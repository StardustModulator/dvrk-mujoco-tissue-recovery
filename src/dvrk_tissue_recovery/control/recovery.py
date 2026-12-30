"""Recovery machinery shared by every benchmark method.

One implementation of the regrasp manoeuvre and the hold after it, the retry
budget, the blackout timer and the latched Tier-2 stop. A method chooses only
its `regrasp_mode`. Everything else is a constant of this module or a setting of
the whole run, so arms with the same mode cannot differ in recovery capability.

`RecoverySelector` optionally replaces the fixed staged regrasp. It changes only
where the next bite is taken. The budget, timers, hold and stop stay the same.

What stays with each controller: its behaviour before a slip, its force and
vessel limits, and how it unloads. Each may slow or reverse the shared hold.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import inf, isfinite, sin
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from ..contracts import (
    CRTKObservation, EstimatorOutput, RecoveryAction, RegimeEstimate, SafetyTier,
)
from .cbf_qp import QPResult, ReleasePhase, RobustISSfCBFQP

RegraspMode = Literal["staged", "direct"]
REGRASP_MODES: tuple[RegraspMode, ...] = ("staged", "direct")

# One regrasp per episode for every method and both modes. Losing the new bite
# calls for release, not another pull.
MAX_RETRIES = 1
# The longest blackout that qualified on the v5 development seeds (pre-registration,
# section 6.4). v4 used 0.70 s, which was also a boundary of its fault ranges.
BLACKOUT_TIMEOUT_S = .90
# The 0.4 mm reserve over the hold goal covers servo and grasp motion.
HOLD_M = .0054


@dataclass(frozen=True)
class RegraspProfile:
    """One return to the original edge and the servo that holds the new bite."""

    duration_s: float
    depth_m: float
    clearance_m: float = 0.
    hold_gain: float = 20.
    hold_pull_mps: float = .012
    hold_release_mps: float = .010
    # Measure extension with the encoder from the new bite, or use the estimate.
    hold_from_bite: bool = True
    # Move the bite along the free edge, parallel to the vessel.
    offset_m: float = 0.


REGRASP_PROFILES: dict[RegraspMode, RegraspProfile] = {
    # Clear the recoiling flap by 5.5 mm, then take a 2 mm deeper bite.
    "staged": RegraspProfile(duration_s=.64, depth_m=.002, clearance_m=.0055),
    # Return straight to a 1.4 mm deeper bite.
    "direct": RegraspProfile(duration_s=.54, depth_m=.0014, hold_gain=24.,
                             hold_pull_mps=.018, hold_from_bite=False),
}


RecoveryStrategy = Literal["retry", "deeper_bite", "shift_site"]
_STAGED = REGRASP_PROFILES["staged"]
# Same duration and hold for all three, so they differ only in the bite.
STRATEGY_PROFILES: dict[RecoveryStrategy, RegraspProfile] = {
    "retry": _STAGED,
    # Reach 1 mm further, and wait up to 1 mm further back so the pads still clear the
    # flap. Like every staged regrasp it never pulls to get there. A bite lost closer
    # in than that, as after a regrasp, opens where it is.
    "deeper_bite": replace(_STAGED, depth_m=.003, clearance_m=.0065),
    "shift_site": replace(_STAGED, offset_m=.0015),
}
RECOVERY_STRATEGIES: tuple[RecoveryStrategy, ...] = tuple(STRATEGY_PROFILES)

# In a light slip the pinch gives way part of the way and still holds tissue. In
# an abrupt one the edge springs back or the blades close onto each other. Set on
# v5 development seeds. The camera sees a few millimetres of slip in one frame,
# so even a light slip reads as tens of mm/s.
LIGHT_RATE_MPS = .120
LIGHT_RECOIL_M = .0045
SNAP_RAD = .025
# A bite that cannot have carried this much, even at the upper end of the
# estimate, has found no usable friction.
MIN_LOAD_N = .30
# Stop early only when that repeats on this many regrasps in a row.
UNLOADED_LIMIT = 2
# And only on an overload that lasts, as the QP supervisor also requires.
OVERLOAD_S = .10


@dataclass(frozen=True)
class BiteOutcome:
    """How one bite ended, measured from CRTK and estimator samples only."""

    strategy: RecoveryStrategy | None  # None for the original bite
    force_before_N: float  # highest estimated traction the bite carried
    force_after_N: float  # estimated traction at the loss
    force_bound_N: float  # highest upper end of the estimate, so 0 without any contact
    slip_rate_mps: float  # fastest measured edge speed relative to the tip
    recoil_m: float  # spring-back of the visible edge out of the blades
    jaw_closure_rad: float  # how far the blades closed onto the lost bite
    contact: bool  # the pinch still held tissue at the loss

    @property
    def light(self) -> bool:
        return (self.contact and self.slip_rate_mps < LIGHT_RATE_MPS
                and self.recoil_m < LIGHT_RECOIL_M and self.jaw_closure_rad < SNAP_RAD)

    @property
    def unloaded(self) -> bool:
        return self.force_bound_N < MIN_LOAD_N


class RecoverySelector:
    """Choose the next bite from how the previous ones ended.

    - A first abrupt loss gets the standard staged regrasp (`retry`).
    - A light slip, or closing on nothing, calls for a `deeper_bite`.
    - A slip that repeats at the same site calls for `shift_site`.
    - No choice, hence a protective stop, if the traction stays over the limit
      or bite after bite carries no load. The machinery also stops once the shared
      retry budget is spent.
    """

    def __init__(self, force_limit_N: float) -> None:
        self.force_limit_N = force_limit_N
        self.reset()

    def reset(self) -> None:
        self.history: list[BiteOutcome] = []
        self.strategy: RecoveryStrategy | None = None
        self._start_bite()

    def _start_bite(self) -> None:
        self._force = self._bound = self._rate = self._recoil = self._jaw = 0.
        self._held = False
        self._over_since = self._seated = inf

    def observe(self, obs: CRTKObservation, est: EstimatorOutput) -> None:
        """Follow the current bite. Call once per tick outside a regrasp."""
        edge = obs.visual_edge
        over = est.tension_hat_N - est.tension_uncertainty_N > self.force_limit_N
        self._over_since = min(self._over_since, obs.timestamp) if over else inf
        if est.contact_detected:
            self._bound = max(self._bound, est.tension_hat_N + est.tension_uncertainty_N)
        if est.contact_detected and est.regime is not RegimeEstimate.SLIP:
            self._held = True
            self._force = max(self._force, est.tension_hat_N)
            self._jaw = max(self._jaw, obs.jaw_pos)
        if not self._held or edge.occluded:
            return
        # Relative to the tip, so an unload by the controller is not a recoil.
        ahead = edge.edge_pos_m[2] - obs.ee_pose[2, 3]
        self._seated = min(self._seated, ahead)
        self._recoil = max(self._recoil, ahead - self._seated)
        if est.regime is RegimeEstimate.SLIP:
            self._rate = max(self._rate, abs(edge.edge_vel_mps[2] - obs.ee_vel[2]))

    def finish(self, obs: CRTKObservation, est: EstimatorOutput) -> BiteOutcome:
        edge, load = obs.visual_edge, 0.
        if est.contact_detected:
            load = est.tension_hat_N
            self._bound = max(self._bound, load + est.tension_uncertainty_N)
        if not self._held and est.regime is RegimeEstimate.SLIP and not edge.occluded:
            # Slipping as it closed. This sample is all there is of the bite.
            self._rate = abs(edge.edge_vel_mps[2] - obs.ee_vel[2])
        return BiteOutcome(
            strategy=self.strategy, force_before_N=self._force,
            force_after_N=load, force_bound_N=self._bound,
            slip_rate_mps=self._rate, recoil_m=self._recoil,
            jaw_closure_rad=max(0., self._jaw - obs.jaw_pos) if self._held else 0.,
            contact=est.contact_detected)

    def choose(self, obs: CRTKObservation, est: EstimatorOutput) -> RecoveryStrategy | None:
        """Close the record of the lost bite and pick the next one, or None to stop."""
        outcome = self.finish(obs, est)
        self.history.append(outcome)
        overloaded = obs.timestamp - self._over_since >= OVERLOAD_S - 1e-12
        self._start_bite()
        if overloaded:
            self.strategy = None
            return None
        regrasps = [o for o in self.history if o.strategy is not None]
        recent = regrasps[-UNLOADED_LIMIT:]
        if len(recent) == UNLOADED_LIMIT and all(o.unloaded for o in recent):
            self.strategy = None
            return None
        self.strategy = self._next(outcome)
        return self.strategy

    @staticmethod
    def _next(outcome: BiteOutcome) -> RecoveryStrategy:
        previous = outcome.strategy
        reach = outcome.light or (previous is not None and not outcome.contact
                                  and outcome.force_before_N == 0.)
        if previous is None:
            return "deeper_bite" if reach else "retry"
        if reach and previous != "deeper_bite":
            return "deeper_bite"
        # Neither the same bite nor a deeper one held here.
        return "deeper_bite" if previous == "shift_site" else "shift_site"


def _ramp(start: float, end: float, fraction: float) -> float:
    t = min(1., max(0., fraction))
    return start + (end - start) * t * t * (3 - 2 * t)


class MountTracker:
    """Infer lateral base motion from world FK and the Classic shaft length.

    No injected amplitude or phase is known.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._previous = None
        self._center_y = 0.

    def update(self, obs: CRTKObservation) -> tuple[float, float]:
        """Return the lateral offset from the edge (m) and mount speed (m/s)."""
        y = obs.ee_pose[1, 3]
        pivot = y - (obs.joint_pos[2] - .0156) * sin(obs.joint_pos[1])
        speed = 0.
        if self._previous is None:
            self._center_y = obs.visual_edge.edge_pos_m[1]
        else:
            previous, t = self._previous
            dt = obs.timestamp - t
            speed = (pivot - previous) / dt if dt > 0. else 0.
        self._previous = pivot, obs.timestamp
        offset = y - self._center_y
        if abs(offset) < .00002 and abs(speed) < .0001:
            return 0., 0.
        return offset, speed


class RecoveryMachinery:
    """Retry budget, regrasp, blackout timer and latched stop on CRTK time.

    A controller calls `hold` for its reference after a regrasp, then `decide`
    once per tick. While `decide` returns REGRASP the axial and jaw commands
    come from `regrasp_motion`. On RASE_STOP_RELEASE it must return `stop`.
    """

    # Only a regrasp uses the budget. A compliant unload keeps the same pinch.
    unload_uses_retry = False

    def __init__(
        self, qp: RobustISSfCBFQP, profile: RegraspProfile | None, *,
        max_retries: int = MAX_RETRIES, occlusion_timeout_s: float = BLACKOUT_TIMEOUT_S,
        release_time_s: float = .20, unload_timeout_s: float = .45,
        release_threshold_N: float = .25, jaw_open_rad: float = .24,
        jaw_closed_rad: float = .038, selector: RecoverySelector | None = None,
    ) -> None:
        if not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be a nonnegative integer")
        if not all(0 < x < inf for x in (occlusion_timeout_s, release_time_s, unload_timeout_s)):
            raise ValueError("Durations must be finite and positive")
        if not 0 < release_threshold_N < inf:
            raise ValueError("Expected a positive finite release threshold")
        if not 0 <= jaw_closed_rad < jaw_open_rad < inf:
            raise ValueError("Invalid jaw range")
        if profile is not None:
            if not 0 < profile.duration_s < inf:
                raise ValueError("Durations must be finite and positive")
            if not 0 < profile.depth_m < inf:
                raise ValueError("Expected a positive regrasp depth")
            if not 0 <= profile.clearance_m < inf:
                raise ValueError("Invalid approach clearance")
            # Also the length of one compliant unload, as in v4.
            self.recovery_time_s = profile.duration_s
        self.qp = qp
        self.profile = profile
        self.selector = selector
        self.max_retries = max_retries
        self.occlusion_timeout_s = occlusion_timeout_s
        self.release_time_s = release_time_s
        self.unload_timeout_s = unload_timeout_s
        self.release_threshold_N = release_threshold_N
        self.jaw_open_rad, self.jaw_closed_rad = jaw_open_rad, jaw_closed_rad
        self.operator_reset()

    @classmethod
    def for_mode(cls, qp: RobustISSfCBFQP, regrasp_mode: RegraspMode, *,
                 recovery_selector: bool = False, retry_budget: int = MAX_RETRIES):
        """Build the benchmark configuration of this machinery."""
        return cls(qp, None).share(regrasp_mode, recovery_selector=recovery_selector,
                                   retry_budget=retry_budget)

    def share(self, regrasp_mode: RegraspMode, *, recovery_selector: bool = False,
              retry_budget: int = MAX_RETRIES):
        """Take every shared setting from the defaults of this module.

        There is deliberately no way to override one of them for one method. The
        selector and the budget are settings of a whole comparison. Give both
        arms the same budget, or the extra attempts are what gets measured.
        """
        if regrasp_mode not in REGRASP_MODES:
            raise ValueError(f"Expected regrasp_mode in {REGRASP_MODES}, got {regrasp_mode!r}")
        if recovery_selector and regrasp_mode != "staged":
            raise ValueError("The recovery selector chooses among staged regrasps")
        RecoveryMachinery.__init__(
            self, self.qp, REGRASP_PROFILES[regrasp_mode], max_retries=retry_budget,
            selector=RecoverySelector(self.qp.F_max) if recovery_selector else None)
        self.unload_uses_retry = False
        return self

    def operator_reset(self) -> None:
        """Explicitly unlock resumption and clear the attempt budget and timers."""
        self.safety_tier = SafetyTier.NOMINAL
        self.recovery_action = RecoveryAction.TRACK_POLICY
        self.retry_count = 0
        self.regrasped = False
        self.release_phase = None
        self._last_time = -inf
        self._blind_since = inf
        self._started = 0.
        self._home = None
        self._bite_z = None
        self._jaw_start = self.last_jaw = self.jaw_closed_rad
        self.site_offset_m = self._next_site = 0.
        if self.selector is not None:
            self.selector.reset()
            self.profile = _STAGED
            self.recovery_time_s = _STAGED.duration_s

    @property
    def strategy(self) -> str:
        """The selected regrasp for telemetry, empty without a selector."""
        return (self.selector.strategy or "") if self.selector is not None else ""

    @property
    def auto_resume_locked(self) -> bool:
        return self.safety_tier is SafetyTier.TIER2_RASE_STOP

    def accept(self, obs: CRTKObservation, est: EstimatorOutput, u_nom: ArrayLike,
               jaw_nom: float, k: float, mount: ArrayLike) -> bool:
        """Advance the clock. False if the sample cannot support a command."""
        now = obs.timestamp
        if not isfinite(now) or now < self._last_time:
            return False
        self._last_time = now
        valid = (0 <= k < inf
                 and all(map(isfinite, (obs.jaw_pos, jaw_nom, est.tension_hat_N,
                                        est.tension_uncertainty_N, est.strain_hat)))
                 and est.tension_uncertainty_N >= 0 and np.isfinite(u_nom).all()
                 and np.isfinite(mount).all() and np.isfinite(obs.ee_pose[:3, 3]).all())
        if valid and self._home is None:
            self._home = obs.ee_pose[:3, 3].copy()
        return bool(valid)

    @staticmethod
    def blind(obs: CRTKObservation, est: EstimatorOutput) -> bool:
        return obs.visual_edge.occluded or est.regime is RegimeEstimate.OCCLUDED

    def blackout_expired(self, now: float, blind: bool) -> bool:
        """Continuous blindness only. A single visible sample restarts the timer."""
        self._blind_since = min(self._blind_since, now) if blind else inf
        return now - self._blind_since >= self.occlusion_timeout_s - 1e-12

    def _begin(self, action: RecoveryAction, obs: CRTKObservation) -> None:
        self.safety_tier = SafetyTier.TIER1_RECOVERY
        self.recovery_action = action
        self.regrasped |= action is RecoveryAction.REGRASP
        self._started, self._jaw_start = obs.timestamp, obs.jaw_pos

    def decide(self, obs: CRTKObservation, est: EstimatorOutput, *,
               stalled: bool = False) -> RecoveryAction:
        """Continue, start or end a recovery. Spend the budget on a new regrasp.

        A slip starts a regrasp, even during an unload. A yield warning aborts
        one, since it never authorizes opening or a deeper bite. A regrasp that
        ends without contact, or a slip once the budget is spent, asks for a stop.
        """
        regrasp = self.recovery_action is RecoveryAction.REGRASP
        yielding = est.regime is RegimeEstimate.YIELD_ONSET
        slipped = est.regime is RegimeEstimate.SLIP
        if self.selector is not None and not regrasp:
            self.selector.observe(obs, est)
        ongoing = (self.safety_tier is SafetyTier.TIER1_RECOVERY
                   and obs.timestamp - self._started < self.recovery_time_s)
        if ongoing and not (yielding if regrasp else slipped):
            return self.recovery_action
        if yielding:
            action = RecoveryAction.COMPLIANT_UNLOAD
        elif slipped or (regrasp and not est.contact_detected):
            action = RecoveryAction.REGRASP
        elif stalled:
            action = RecoveryAction.COMPLIANT_UNLOAD
        else:
            self.safety_tier = SafetyTier.NOMINAL
            self.recovery_action = RecoveryAction.TRACK_POLICY
            return self.recovery_action
        if action is RecoveryAction.REGRASP or self.unload_uses_retry:
            if self.retry_count >= self.max_retries:
                return RecoveryAction.RASE_STOP_RELEASE
            if action is RecoveryAction.REGRASP and not self._select(obs, est):
                return RecoveryAction.RASE_STOP_RELEASE
            self.retry_count += 1
        self._begin(action, obs)
        return action

    def _select(self, obs: CRTKObservation, est: EstimatorOutput) -> bool:
        """Set up the selected bite. False if the selector finds none worth trying."""
        if self.selector is None:
            return True
        strategy = self.selector.choose(obs, est)
        if strategy is None:
            return False
        self.profile = STRATEGY_PROFILES[strategy]
        self.recovery_time_s = self.profile.duration_s
        # Drop a shift that a yield warning aborted before the jaws opened.
        self._next_site = self.site_offset_m
        if self.profile.offset_m:
            # Go to the side away from the last site, or from any lateral drift.
            side = self.site_offset_m or obs.ee_pose[1, 3] - self._home[1]
            self._next_site = -self.profile.offset_m if side > 0. else self.profile.offset_m
        return True

    def regrasp_motion(self, obs: CRTKObservation, u_nom: ArrayLike) -> tuple[np.ndarray, float]:
        """Replace the axial and jaw commands. Keep the transverse alignment.

        The controller aligns the tip with `site_offset_m`, which changes here
        only once the jaws are open.
        """
        profile, axis = self.profile, self.qp.pull_axis
        phase = (obs.timestamp - self._started) / self.recovery_time_s
        if phase >= .15:
            self.site_offset_m = self._next_site
        velocity = np.array(u_nom, dtype=float)
        velocity -= axis * (axis @ velocity)
        travel = axis @ (obs.ee_pose[:3, 3] - self._home)
        if profile.clearance_m:
            # Let the flap recoil while opening and recentering. Keep
            # the distal pads clear until the jaw ramp has settled.
            if phase < .28:
                speed = np.clip(30. * (travel - profile.clearance_m), 0., .036)
            else:
                speed = np.clip(30. * (travel + profile.depth_m), -.02, .036)
            jaw = _ramp(self._jaw_start, self.jaw_open_rad, phase / .15)
        else:
            speed = np.clip(35. * (travel + profile.depth_m), -.02, .036)
            jaw = _ramp(self._jaw_start, self.jaw_open_rad, (phase - .1) / .2)
        velocity -= axis * speed
        if phase >= .6:
            jaw = _ramp(self.jaw_open_rad, self.jaw_closed_rad, (phase - .6) / .27)
        return velocity, jaw

    def hold(self, obs: CRTKObservation, est: EstimatorOutput) -> tuple[float, float] | None:
        """Vertical velocity and jaw angle for the new bite, or None before a regrasp."""
        if not self.regrasped:
            return None
        profile, z = self.profile, obs.ee_pose[2, 3]
        if self._bite_z is None or self.recovery_action is RecoveryAction.REGRASP:
            # Re-zero on leaving the regrasp state.
            self._bite_z = z
        # A gentle encoder servo avoids chasing pixel jumps under a marginal
        # pinch. The slip detector still sees the moving RGB edge.
        extension = (self._bite_z - z if profile.hold_from_bite
                     else est.strain_hat * self.qp.rest_length_m)
        speed = np.clip(profile.hold_gain * (extension - HOLD_M),
                        -profile.hold_pull_mps, profile.hold_release_mps)
        return float(speed), self.jaw_closed_rad

    def stop(
        self, obs: CRTKObservation, est: EstimatorOutput, k: float, mount: ArrayLike,
        *, invalid: bool = False,
    ) -> QPResult:
        """Latch on entry. Only the bounded unloading motion may precede freeze."""
        if not self.auto_resume_locked:
            self.safety_tier = SafetyTier.TIER2_RASE_STOP
            self.recovery_action = RecoveryAction.RASE_STOP_RELEASE
            self.release_phase = ReleasePhase.SAFE_UNLOAD
            self._jaw_start = obs.jaw_pos if isfinite(obs.jaw_pos) else self.jaw_closed_rad
            # Under load the blades are wider than their commanded angle.
            # Switching to the measured angle here would remove pinch effort.
            if est.contact_detected and not invalid:
                self._jaw_start = min(self._jaw_start, self.last_jaw)
            self._started = self._last_time
        if self._started == -inf:
            self._started = self._last_time
        elapsed = self._last_time - self._started if isfinite(self._started) else 0.
        if self.release_phase is ReleasePhase.SAFE_UNLOAD:
            load = est.tension_hat_N
            if not invalid and est.contact_detected and obs.visual_edge.occluded:
                # A low motor sample during blackout need not mean the
                # pinch is unloaded. Cross-check against the last stiffness
                # fit and extension propagated from insertion travel.
                load = max(load, k * self.qp.rest_length_m * est.strain_hat)
            if (not invalid and load >= self.release_threshold_N
                    and elapsed < self.unload_timeout_s - 1e-12):
                # Approximate exponential unloading, capped at the arm slew
                # limit. Keep all fixture, strain and force rows in the loop.
                speed = min(self.qp.v_max, 20. * load / max(k, 1.))
                cmd = self.qp.solve(obs, est, -speed * self.qp.pull_axis, self._jaw_start,
                                    K_eff=k, v_mount=mount)
                return replace(cmd, safety_tier=self.safety_tier, recovery_action=self.recovery_action,
                               retry_count=self.retry_count, auto_resume_locked=True,
                               release_phase=self.release_phase)
            self.release_phase = ReleasePhase.SAFE_RELEASE_FREEZE
            self._started, elapsed = self._last_time, 0.

        jaw = _ramp(self._jaw_start, max(self.jaw_open_rad, self._jaw_start),
                    elapsed / self.release_time_s)
        try:
            h_force, h_strain, h_nogo = self.qp.barriers(obs, est)
        except (ArithmeticError, ValueError):
            h_force = h_strain = h_nogo = 0.
        return QPResult(
            ee_vel_cmd=np.zeros(3), jaw_pos_cmd=jaw, cbf_active=False, slack_used=0.,
            qp_status="rase_stop", solve_time_ms=0., h_force=h_force,
            h_strain=h_strain, h_nogo=h_nogo, safety_tier=self.safety_tier,
            recovery_action=self.recovery_action, retry_count=self.retry_count,
            auto_resume_locked=True, release_phase=self.release_phase,
        )
