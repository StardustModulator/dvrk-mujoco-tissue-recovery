"""In-silico IEC 80601-2-77-aligned two-tier safety supervision."""
from __future__ import annotations

from dataclasses import replace
from math import inf, isfinite

import numpy as np
from numpy.typing import ArrayLike

from ..contracts import (
    CBFCommand, CRTKObservation, EstimatorOutput, RecoveryAction, RegimeEstimate, SafetyTier,
)
from .cbf_qp import RobustISSfCBFQP


def _ramp(start: float, end: float, fraction: float) -> float:
    t = min(1., max(0., fraction))
    return start + (end - start) * t * t * (3 - 2 * t)


class SafetySupervisor:
    """Bounded recovery with a latched protective stop, timed by CRTK timestamps.

    One retry is consumed on entry to each attempt. An unresolved anomaly
    at the end of the last allowed attempt requires operator intervention.
    """

    def __init__(
        self, qp: RobustISSfCBFQP | None = None, *, max_retries: int = 2,
        recovery_time_s: float = 0.25, saturation_timeout_s: float = 0.12,
        occlusion_timeout_s: float = 0.30, violation_timeout_s: float = 0.10,
        release_time_s: float = 0.20, jaw_open_rad: float = 0.24,
        jaw_closed_rad: float = 0.038, regrasp_depth_m: float | None = None,
    ) -> None:
        if not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be a nonnegative integer")
        if not all(0 < x < inf for x in (recovery_time_s, saturation_timeout_s,
                                          occlusion_timeout_s, violation_timeout_s, release_time_s)):
            raise ValueError("Durations must be finite and positive")
        if not 0 <= jaw_closed_rad < jaw_open_rad < inf:
            raise ValueError("Invalid jaw range")
        self.qp = qp if qp is not None else RobustISSfCBFQP()
        self.max_retries = max_retries
        self.recovery_time_s = recovery_time_s
        self.saturation_timeout_s = saturation_timeout_s
        self.occlusion_timeout_s = occlusion_timeout_s
        self.violation_timeout_s = violation_timeout_s
        self.release_time_s = release_time_s
        self.jaw_open_rad, self.jaw_closed_rad = jaw_open_rad, jaw_closed_rad
        if regrasp_depth_m is not None and not 0 < regrasp_depth_m < inf:
            raise ValueError("Expected a positive regrasp depth")
        self.regrasp_depth_m = regrasp_depth_m
        self.operator_reset()

    def operator_reset(self) -> None:
        """Explicitly unlock resumption and clear the attempt budget and timers."""
        self.safety_tier = SafetyTier.NOMINAL
        self.recovery_action = RecoveryAction.TRACK_POLICY
        self.retry_count = 0
        self._last_time = -inf
        self._saturated_since = self._blind_since = self._unsafe_since = inf
        self._started = 0.
        self._home = None
        self._jaw_start = self.jaw_closed_rad

    @property
    def auto_resume_locked(self) -> bool:
        return self.safety_tier is SafetyTier.TIER2_RASE_STOP

    def _stop(self, obs: CRTKObservation, est: EstimatorOutput) -> CBFCommand:
        if not self.auto_resume_locked:
            self.safety_tier = SafetyTier.TIER2_RASE_STOP
            self.recovery_action = RecoveryAction.RASE_STOP_RELEASE
            self._jaw_start = obs.jaw_pos if isfinite(obs.jaw_pos) else self.jaw_closed_rad
            self._started = self._last_time
        if self._started == -inf:
            self._started = self._last_time
        elapsed = self._last_time - self._started if isfinite(self._started) else 0.
        jaw = _ramp(self._jaw_start, max(self.jaw_open_rad, self._jaw_start),
                    elapsed / self.release_time_s)
        try:
            h_force, h_strain, h_nogo = self.qp.barriers(obs, est)
        except (ArithmeticError, ValueError):
            h_force = h_strain = h_nogo = 0.
        return CBFCommand(
            ee_vel_cmd=np.zeros(3), jaw_pos_cmd=jaw, cbf_active=False, slack_used=0.,
            qp_status="rase_stop", solve_time_ms=0., h_force=h_force,
            h_strain=h_strain, h_nogo=h_nogo, safety_tier=self.safety_tier,
            recovery_action=self.recovery_action, retry_count=self.retry_count,
            auto_resume_locked=True,
        )

    def _recover(self, obs: CRTKObservation, est: EstimatorOutput, u_nom: ArrayLike) -> CBFCommand:
        axis = self.qp.pull_axis
        if self.regrasp_depth_m is not None:
            # Unload the pinch before opening. Approach a deeper bite on the
            # original edge, preserving transverse alignment throughout.
            elapsed = obs.timestamp - self._started
            phase = elapsed / self.recovery_time_s
            velocity = np.array(u_nom, dtype=float)
            velocity -= axis * (axis @ velocity)
            if self.recovery_action == RecoveryAction.COMPLIANT_UNLOAD and elapsed < .06:
                return self.qp.solve(obs, est, velocity - .015 * axis, self.jaw_closed_rad)
            self.recovery_action = RecoveryAction.REGRASP
            distance = axis @ (obs.ee_pose[:3, 3] - self._home) + self.regrasp_depth_m
            velocity -= axis * np.clip(35. * distance, -.02, .036)
            if phase < .6:
                jaw = _ramp(self._jaw_start, self.jaw_open_rad, (phase - .1) / .2)
            else:
                jaw = _ramp(self.jaw_open_rad, self.jaw_closed_rad, (phase - .6) / .27)
        elif self.recovery_action is RecoveryAction.REGRASP:
            # Open while backing off, approach with open jaws, then re-close at rest.
            phase = (obs.timestamp - self._started) / self.recovery_time_s
            speed = 0.3 * self.qp.v_max
            if phase < 0.3:
                velocity = -speed * axis
                jaw = _ramp(self._jaw_start, self.jaw_open_rad, phase / 0.3)
            elif phase < 0.6:
                velocity = speed * axis
                jaw = self.jaw_open_rad
            else:
                velocity = np.zeros(3)
                jaw = _ramp(self.jaw_open_rad, self.jaw_closed_rad, (phase - 0.6) / 0.4)
        else:
            # Saturated axial admittance with a small retreat even after softening.
            load = (est.tension_hat_N + est.tension_uncertainty_N) / self.qp.F_max
            speed = self.qp.v_max * min(0.5, max(0.1, 0.5 * load))
            velocity, jaw = -speed * axis, self._jaw_start
        return self.qp.solve(obs, est, velocity, jaw)

    def step(
        self, obs: CRTKObservation, est: EstimatorOutput, u_nom: ArrayLike,
        jaw_nom: float, *, unrecoverable_fault: bool = False,
    ) -> CBFCommand:
        now = obs.timestamp
        bad_clock = not isfinite(now) or now < self._last_time
        if not bad_clock:
            self._last_time = now
        if self.auto_resume_locked or unrecoverable_fault or bad_clock:
            return self._stop(obs, est)
        if (not all(map(isfinite, (obs.jaw_pos, jaw_nom, est.tension_hat_N,
                                   est.tension_uncertainty_N, est.strain_hat)))
                or est.tension_uncertainty_N < 0 or not np.isfinite(u_nom).all()
                or not np.isfinite(obs.ee_pose[:3, 3]).all()):
            return self._stop(obs, est)

        if self._home is None:
            self._home = obs.ee_pose[:3, 3].copy()
        # Probe policy saturation even during recovery, so changing the reference
        # to a retreat cannot hide a persistent occluded deadlock.
        nominal = self.qp.solve(obs, est, u_nom, jaw_nom)
        probe = (nominal.qp_status, nominal.solve_time_ms)
        saturated = nominal.cbf_active and (
            nominal.slack_used > 1e-9 or
            np.max(abs(nominal.ee_vel_cmd - np.clip(u_nom, -self.qp.v_max, self.qp.v_max))) > 1e-8
        )
        blind = obs.visual_edge.occluded or est.regime is RegimeEstimate.OCCLUDED
        unsafe = (min(nominal.h_force, nominal.h_strain, nominal.h_nogo) < -1e-10
                  or nominal.qp_status != "optimal")
        # A regulated hold within the goal region is not a deadlock.
        strip = self.regrasp_depth_m is not None
        stalled = saturated and (not strip or est.strain_hat * self.qp.rest_length_m < .005)
        self._saturated_since = min(self._saturated_since, now) if stalled else inf
        self._blind_since = min(self._blind_since, now) if blind and (saturated or strip) else inf
        self._unsafe_since = min(self._unsafe_since, now) if unsafe else inf
        if (now - self._unsafe_since >= self.violation_timeout_s
                or now - self._blind_since >= self.occlusion_timeout_s):
            return replace(self._stop(obs, est), qp_samples=(probe,))

        regrasp = self.recovery_action is RecoveryAction.REGRASP
        yielding = est.regime is RegimeEstimate.YIELD_ONSET
        ongoing = (self.safety_tier is SafetyTier.TIER1_RECOVERY
                   and now - self._started < self.recovery_time_s)
        if not ongoing or (regrasp and yielding):
            if yielding:
                action = RecoveryAction.COMPLIANT_UNLOAD
            elif est.regime is RegimeEstimate.SLIP or (regrasp and not est.contact_detected):
                action = RecoveryAction.REGRASP
            elif now - self._saturated_since >= self.saturation_timeout_s:
                action = RecoveryAction.COMPLIANT_UNLOAD
            else:
                self.safety_tier = SafetyTier.NOMINAL
                self.recovery_action = RecoveryAction.TRACK_POLICY
                return replace(nominal, retry_count=self.retry_count)

            if self.retry_count >= self.max_retries:
                return replace(self._stop(obs, est), qp_samples=(probe,))
            self._saturated_since = inf
            self.retry_count += 1
            self.safety_tier = SafetyTier.TIER1_RECOVERY
            self.recovery_action = action
            self._started, self._jaw_start = now, obs.jaw_pos

        cmd = self._recover(obs, est, u_nom)
        return replace(cmd, safety_tier=self.safety_tier, recovery_action=self.recovery_action,
                       retry_count=self.retry_count, solve_time_ms=nominal.solve_time_ms + cmd.solve_time_ms,
                       qp_samples=(probe, (cmd.qp_status, cmd.solve_time_ms)))
