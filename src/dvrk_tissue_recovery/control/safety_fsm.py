"""Two-tier safety supervisor (local recovery + latched protective stop)."""
from __future__ import annotations

from dataclasses import replace
from math import inf, isfinite

import numpy as np
from numpy.typing import ArrayLike

from ..contracts import (
    CBFCommand, CRTKObservation, EstimatorOutput, RecoveryAction, RegimeEstimate, SafetyTier,
)
from .cbf_qp import QPResult, ReleasePhase, RobustISSfCBFQP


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
        approach_clearance_m: float = 0.,
        unload_timeout_s: float = 0.45, release_threshold_N: float = 0.25,
    ) -> None:
        if not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be a nonnegative integer")
        if not all(0 < x < inf for x in (recovery_time_s, saturation_timeout_s,
                                          occlusion_timeout_s, violation_timeout_s, release_time_s,
                                          unload_timeout_s)):
            raise ValueError("Durations must be finite and positive")
        if not 0 < release_threshold_N < inf:
            raise ValueError("Expected a positive finite release threshold")
        if not 0 <= jaw_closed_rad < jaw_open_rad < inf:
            raise ValueError("Invalid jaw range")
        self.qp = qp if qp is not None else RobustISSfCBFQP()
        self.max_retries = max_retries
        self.recovery_time_s = recovery_time_s
        self.saturation_timeout_s = saturation_timeout_s
        self.occlusion_timeout_s = occlusion_timeout_s
        self.violation_timeout_s = violation_timeout_s
        self.release_time_s = release_time_s
        self.unload_timeout_s = unload_timeout_s
        self.release_threshold_N = release_threshold_N
        self.jaw_open_rad, self.jaw_closed_rad = jaw_open_rad, jaw_closed_rad
        if regrasp_depth_m is not None and not 0 < regrasp_depth_m < inf:
            raise ValueError("Expected a positive regrasp depth")
        self.regrasp_depth_m = regrasp_depth_m
        if not 0 <= approach_clearance_m < inf:
            raise ValueError("Invalid approach clearance")
        self.approach_clearance_m = approach_clearance_m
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
        self._progress = 0.
        self._jaw_start = self.jaw_closed_rad
        self._last_jaw = self.jaw_closed_rad
        self.release_phase = None

    @property
    def auto_resume_locked(self) -> bool:
        return self.safety_tier is SafetyTier.TIER2_RASE_STOP

    def _stop(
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
                self._jaw_start = min(self._jaw_start, self._last_jaw)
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

    def _recover(self, obs: CRTKObservation, est: EstimatorOutput, u_nom: ArrayLike):
        axis = self.qp.pull_axis
        if self.regrasp_depth_m is not None:
            # Approach a deeper bite on the original edge, preserving
            # transverse alignment throughout.
            elapsed = obs.timestamp - self._started
            phase = elapsed / self.recovery_time_s
            velocity = np.array(u_nom, dtype=float)
            velocity -= axis * (axis @ velocity)
            if self.recovery_action is RecoveryAction.COMPLIANT_UNLOAD:
                # Preserve the task's compliant backoff and pinch. A yield
                # warning alone never authorizes opening or a deeper bite.
                return velocity + min(0., axis @ u_nom) * axis, self.jaw_closed_rad
            travel = axis @ (obs.ee_pose[:3, 3] - self._home)
            if self.approach_clearance_m:
                # Let the flap recoil while opening and recentering. Keep
                # the distal pads clear until the jaw ramp has settled.
                if phase < .28:
                    speed = np.clip(30. * (travel - self.approach_clearance_m), 0., .036)
                else:
                    speed = np.clip(30. * (travel + self.regrasp_depth_m), -.02, .036)
                jaw = _ramp(self._jaw_start, self.jaw_open_rad, phase / .15)
            else:
                # Direct return used by the qp_supervisor_direct comparator.
                speed = np.clip(35. * (travel + self.regrasp_depth_m), -.02, .036)
                jaw = _ramp(self._jaw_start, self.jaw_open_rad, (phase - .1) / .2)
            velocity -= axis * speed
            if phase >= .6:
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
        return velocity, jaw

    @staticmethod
    def _with_probe(cmd: QPResult, probe: QPResult) -> QPResult:
        """Count the policy probe and any second, actually executed QP."""
        samples = ((probe.qp_status, probe.solve_time_ms),)
        if cmd.qp_status != "rase_stop":
            samples += ((cmd.qp_status, cmd.solve_time_ms),)
        return replace(cmd, qp_samples=samples, solve_time_ms=probe.solve_time_ms + cmd.solve_time_ms)

    def _blackout_expired(self, now: float, blind: bool) -> bool:
        self._blind_since = min(self._blind_since, now) if blind else inf
        return now - self._blind_since >= self.occlusion_timeout_s - 1e-12

    def guard_backoff(self, obs: CRTKObservation, est: EstimatorOutput,
                      command: CBFCommand) -> CBFCommand:
        """Pass the heuristic through unchanged until blindness or a failed retry.

        The QP is used only for the common protective unload after latching.
        """
        now = obs.timestamp
        invalid = not isfinite(now) or now < self._last_time
        if not invalid:
            self._last_time = now
        blind = obs.visual_edge.occluded or est.regime is RegimeEstimate.OCCLUDED
        failed = (command.retry_count and command.recovery_action != RecoveryAction.REGRASP
                  and (est.regime is RegimeEstimate.SLIP or not est.contact_detected))
        if self.auto_resume_locked or invalid or self._blackout_expired(now, blind) or failed:
            return self._stop(obs, est, self.qp.stiffness(est, None), (0., 0., 0.), invalid=invalid)
        self._last_jaw = command.jaw_pos_cmd
        self.retry_count = command.retry_count
        return command

    def step(
        self, obs: CRTKObservation, est: EstimatorOutput, u_nom: ArrayLike,
        jaw_nom: float, *, unrecoverable_fault: bool = False,
        K_eff: float | None = None, v_mount: ArrayLike = (0., 0., 0.),
    ) -> QPResult:
        now = obs.timestamp
        bad_clock = not isfinite(now) or now < self._last_time
        if not bad_clock:
            self._last_time = now
        k = self.qp.stiffness(est, K_eff)
        invalid = (bad_clock or not 0 <= k < inf
                   or not all(map(isfinite, (obs.jaw_pos, jaw_nom, est.tension_hat_N,
                                             est.tension_uncertainty_N, est.strain_hat)))
                   or est.tension_uncertainty_N < 0 or not np.isfinite(u_nom).all()
                   or not np.isfinite(v_mount).all() or not np.isfinite(obs.ee_pose[:3, 3]).all())
        if self.auto_resume_locked or unrecoverable_fault or invalid:
            return self._stop(obs, est, k, v_mount, invalid=invalid)

        if self._home is None:
            self._home = obs.ee_pose[:3, 3].copy()
        # Probe policy saturation even during recovery, so changing the reference
        # to a retreat cannot hide a persistent occluded deadlock.
        nominal = self.qp.solve(obs, est, u_nom, jaw_nom, K_eff=k, v_mount=v_mount)
        reference = np.clip(np.asarray(u_nom) - v_mount, -self.qp.v_max, self.qp.v_max)
        saturated = nominal.cbf_active and (
            nominal.slack_used > 1e-9 or
            np.max(abs(nominal.ee_vel_cmd - reference)) > 1e-8
        )
        blind = obs.visual_edge.occluded or est.regime is RegimeEstimate.OCCLUDED
        # Losing vision increases Delta_F abruptly. Keep the full force
        # constraint, but distinguish an uncertain upper bound during measured
        # relief from a sustained overload. Blindness has its own hard timeout.
        relieving = (blind and est.tension_hat_N < self.qp.F_max
                     and self.qp.pull_axis @ obs.ee_vel[:3] < -.002)
        unsafe = (nominal.h_strain < -1e-10 or nominal.qp_status != "optimal"
                  or (nominal.h_force < -1e-10 and not relieving))
        # A binding rate limit can still advance the grip. Restart the
        # deadlock timer for each 0.25 mm of measured axial progress.
        stalled = saturated
        if self.regrasp_depth_m is not None:
            progress = self.qp.pull_axis @ (obs.ee_pose[:3, 3] - self._home)
            # Lateral fixture regulation alone cannot diagnose a blocked pull.
            # The RGB edge can sit one pixel below the goal throughout a
            # steady pinch. Accept encoder travel only within one pixel of
            # the visible edge. Slip, overload and outage checks stay active.
            stretch = est.strain_hat * self.qp.rest_length_m
            held = (est.contact_detected and not blind and progress >= .005
                    and abs(progress - stretch) <= .0006)
            stalled = (saturated and nominal.force_barrier_active
                       and stretch < .005 and not held
                       and progress < self._progress + .00025)
            if not stalled or progress < self._progress:
                self._progress = progress
        self._saturated_since = min(self._saturated_since, now) if stalled else inf
        self._unsafe_since = min(self._unsafe_since, now) if unsafe else inf
        if (nominal.h_nogo < 0. or now - self._unsafe_since >= self.violation_timeout_s
                or self._blackout_expired(now, blind)):
            return self._with_probe(self._stop(obs, est, k, v_mount), nominal)

        regrasp = self.recovery_action is RecoveryAction.REGRASP
        yielding = est.regime is RegimeEstimate.YIELD_ONSET
        ongoing = (self.safety_tier is SafetyTier.TIER1_RECOVERY
                   and now - self._started < self.recovery_time_s)
        slipped = est.regime is RegimeEstimate.SLIP
        if not ongoing or (regrasp and yielding) or (slipped and not regrasp):
            if yielding:
                action = RecoveryAction.COMPLIANT_UNLOAD
            elif slipped or (regrasp and not est.contact_detected):
                action = RecoveryAction.REGRASP
            elif now - self._saturated_since >= self.saturation_timeout_s:
                action = RecoveryAction.COMPLIANT_UNLOAD
            else:
                self.safety_tier = SafetyTier.NOMINAL
                self.recovery_action = RecoveryAction.TRACK_POLICY
                self._last_jaw = nominal.jaw_pos_cmd
                return replace(nominal, retry_count=self.retry_count)

            if self.retry_count >= self.max_retries:
                return self._with_probe(self._stop(obs, est, k, v_mount), nominal)
            self._saturated_since = inf
            self.retry_count += 1
            self.safety_tier = SafetyTier.TIER1_RECOVERY
            self.recovery_action = action
            self._started, self._jaw_start = now, obs.jaw_pos

        velocity, jaw = self._recover(obs, est, u_nom)
        cmd = self.qp.solve(obs, est, velocity, jaw, K_eff=k, v_mount=v_mount)
        self._last_jaw = cmd.jaw_pos_cmd
        return self._with_probe(replace(cmd, safety_tier=self.safety_tier,
                                        recovery_action=self.recovery_action,
                                        retry_count=self.retry_count), nominal)
