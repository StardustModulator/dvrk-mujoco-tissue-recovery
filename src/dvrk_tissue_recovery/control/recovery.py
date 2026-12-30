"""Recovery machinery shared by every benchmark method.

One implementation of the regrasp manoeuvre and the hold after it, the retry
budget, the blackout timer and the latched Tier-2 stop. A method chooses only
its `regrasp_mode`. Everything else is a constant of this module, so arms with
the same mode cannot differ in recovery capability.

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
BLACKOUT_TIMEOUT_S = .70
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


REGRASP_PROFILES: dict[RegraspMode, RegraspProfile] = {
    # Clear the recoiling flap by 5.5 mm, then take a 2 mm deeper bite.
    "staged": RegraspProfile(duration_s=.64, depth_m=.002, clearance_m=.0055),
    # Return straight to a 1.4 mm deeper bite.
    "direct": RegraspProfile(duration_s=.54, depth_m=.0014, hold_gain=24.,
                             hold_pull_mps=.018, hold_from_bite=False),
}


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
        jaw_closed_rad: float = .038,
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
        self.max_retries = max_retries
        self.occlusion_timeout_s = occlusion_timeout_s
        self.release_time_s = release_time_s
        self.unload_timeout_s = unload_timeout_s
        self.release_threshold_N = release_threshold_N
        self.jaw_open_rad, self.jaw_closed_rad = jaw_open_rad, jaw_closed_rad
        self.operator_reset()

    @classmethod
    def for_mode(cls, qp: RobustISSfCBFQP, regrasp_mode: RegraspMode):
        """Build the benchmark configuration of this machinery."""
        return cls(qp, None).share(regrasp_mode)

    def share(self, regrasp_mode: RegraspMode):
        """Take every shared setting from the defaults of this module.

        There is deliberately no way to override one of them for one method.
        """
        if regrasp_mode not in REGRASP_MODES:
            raise ValueError(f"Expected regrasp_mode in {REGRASP_MODES}, got {regrasp_mode!r}")
        RecoveryMachinery.__init__(self, self.qp, REGRASP_PROFILES[regrasp_mode])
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
            self.retry_count += 1
        self._begin(action, obs)
        return action

    def regrasp_motion(self, obs: CRTKObservation, u_nom: ArrayLike) -> tuple[np.ndarray, float]:
        """Replace the axial and jaw commands. Keep the transverse alignment."""
        profile, axis = self.profile, self.qp.pull_axis
        phase = (obs.timestamp - self._started) / self.recovery_time_s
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
