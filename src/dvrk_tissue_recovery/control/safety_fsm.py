"""Two-tier safety supervisor (local recovery + latched protective stop)."""
from __future__ import annotations

from dataclasses import replace
from math import inf

import numpy as np
from numpy.typing import ArrayLike

from ..contracts import CRTKObservation, EstimatorOutput, RecoveryAction
from .cbf_qp import QPResult, RobustISSfCBFQP
from .recovery import MAX_RETRIES, RecoveryMachinery, RegraspMode, RegraspProfile, _ramp


class SafetySupervisor(RecoveryMachinery):
    """QP-filtered recovery on the shared machinery, timed by CRTK timestamps.

    `for_mode` builds the benchmark configuration. The constructor keeps the
    generic settings, where every attempt uses a retry, including an unload.
    An unresolved anomaly at the end of the last allowed attempt requires
    operator intervention.
    """

    unload_uses_retry = True

    def __init__(
        self, qp: RobustISSfCBFQP | None = None, *, max_retries: int = 2,
        recovery_time_s: float = 0.25, saturation_timeout_s: float = 0.12,
        occlusion_timeout_s: float = 0.30, violation_timeout_s: float = 0.10,
        release_time_s: float = 0.20, jaw_open_rad: float = 0.24,
        jaw_closed_rad: float = 0.038, regrasp_depth_m: float | None = None,
        approach_clearance_m: float = 0.,
        unload_timeout_s: float = 0.45, release_threshold_N: float = 0.25,
    ) -> None:
        if not all(0 < x < inf for x in (recovery_time_s, saturation_timeout_s, violation_timeout_s)):
            raise ValueError("Durations must be finite and positive")
        if not 0 <= approach_clearance_m < inf:
            raise ValueError("Invalid approach clearance")
        self.recovery_time_s = recovery_time_s
        self.saturation_timeout_s = saturation_timeout_s
        self.violation_timeout_s = violation_timeout_s
        profile = None if regrasp_depth_m is None else RegraspProfile(
            recovery_time_s, regrasp_depth_m, approach_clearance_m)
        super().__init__(
            qp if qp is not None else RobustISSfCBFQP(), profile, max_retries=max_retries,
            occlusion_timeout_s=occlusion_timeout_s, release_time_s=release_time_s,
            unload_timeout_s=unload_timeout_s, release_threshold_N=release_threshold_N,
            jaw_open_rad=jaw_open_rad, jaw_closed_rad=jaw_closed_rad)

    @classmethod
    def for_mode(cls, qp: RobustISSfCBFQP, regrasp_mode: RegraspMode, *,
                 recovery_selector: bool = False, retry_budget: int = MAX_RETRIES,
                 saturation_timeout_s: float = .20) -> SafetySupervisor:
        """Shared budget, regrasp and timers. Only QP deadlock detection is local."""
        supervisor = cls(qp, saturation_timeout_s=saturation_timeout_s)
        return supervisor.share(regrasp_mode, recovery_selector=recovery_selector,
                                retry_budget=retry_budget)

    def operator_reset(self) -> None:
        super().operator_reset()
        self._saturated_since = self._unsafe_since = inf
        self._progress = 0.

    def _begin(self, action: RecoveryAction, obs: CRTKObservation) -> None:
        super()._begin(action, obs)
        self._saturated_since = inf

    def _recover(self, obs: CRTKObservation, est: EstimatorOutput, u_nom: ArrayLike):
        axis = self.qp.pull_axis
        regrasp = self.recovery_action is RecoveryAction.REGRASP
        if self.profile is not None:
            if regrasp:
                return self.regrasp_motion(obs, u_nom)
            # Preserve the task's compliant backoff and pinch. A yield
            # warning alone never authorizes opening or a deeper bite.
            velocity = np.array(u_nom, dtype=float)
            velocity -= axis * (axis @ velocity)
            return velocity + min(0., axis @ u_nom) * axis, self.jaw_closed_rad
        if regrasp:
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

    def step(
        self, obs: CRTKObservation, est: EstimatorOutput, u_nom: ArrayLike,
        jaw_nom: float, *, unrecoverable_fault: bool = False,
        K_eff: float | None = None, v_mount: ArrayLike = (0., 0., 0.),
    ) -> QPResult:
        k = self.qp.stiffness(est, K_eff)
        valid = self.accept(obs, est, u_nom, jaw_nom, k, v_mount)
        now = obs.timestamp
        if self.auto_resume_locked or unrecoverable_fault or not valid:
            return self.stop(obs, est, k, v_mount, invalid=not valid)
        # Probe policy saturation even during recovery, so changing the reference
        # to a retreat cannot hide a persistent occluded deadlock.
        nominal = self.qp.solve(obs, est, u_nom, jaw_nom, K_eff=k, v_mount=v_mount)
        reference = np.clip(np.asarray(u_nom) - v_mount, -self.qp.v_max, self.qp.v_max)
        saturated = nominal.cbf_active and (
            nominal.slack_used > 1e-9 or
            np.max(abs(nominal.ee_vel_cmd - reference)) > 1e-8
        )
        blind = self.blind(obs, est)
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
        if self.profile is not None:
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
                or self.blackout_expired(now, blind)):
            return self._with_probe(self.stop(obs, est, k, v_mount), nominal)

        action = self.decide(obs, est,
                             stalled=now - self._saturated_since >= self.saturation_timeout_s)
        if action is RecoveryAction.RASE_STOP_RELEASE:
            return self._with_probe(self.stop(obs, est, k, v_mount), nominal)
        if action is RecoveryAction.TRACK_POLICY:
            self.last_jaw = nominal.jaw_pos_cmd
            return replace(nominal, retry_count=self.retry_count, recovery_strategy=self.strategy)
        velocity, jaw = self._recover(obs, est, u_nom)
        cmd = self.qp.solve(obs, est, velocity, jaw, K_eff=k, v_mount=v_mount)
        self.last_jaw = cmd.jaw_pos_cmd
        return self._with_probe(replace(cmd, safety_tier=self.safety_tier,
                                        recovery_action=self.recovery_action,
                                        retry_count=self.retry_count,
                                        recovery_strategy=self.strategy), nominal)
