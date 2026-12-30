"""Observation-only task references for the anchored flap."""
from __future__ import annotations

from dataclasses import replace
from math import exp

import numpy as np

from ..contracts import CBFCommand, RecoveryAction, RegimeEstimate, SafetyTier
from .cbf_qp import RobustISSfCBFQP
from .recovery import HOLD_M, MAX_RETRIES, MountTracker, RecoveryMachinery, RegraspMode
from .registration import (
    NOMINAL_RESERVE_M, RegistrationMode, VesselRegistration, vessel_fixture,
)
from .safety_fsm import SafetySupervisor


def _strip_qp():
    """The same nominal geometry and isotropic engineering reserve for every QP."""
    return RobustISSfCBFQP(
        F_max=3.5, K_eff=155., eps_max=.35, strain_reserve_m=.0002,
        alpha_force=3., issf_gain=2e-6,
        fixtures=[vessel_fixture()], nogo_reserve_m=NOMINAL_RESERVE_M, fixture_dt_s=.01, registration_m=(0., 0., 0.))


class RawBCFilter:
    """Project the unmodified network action, with no task servo or recovery."""

    def __init__(self):
        self.qp = _strip_qp()

    def __call__(self, obs, est, action):
        return self.qp.solve(obs, est, action[:3], action[3])


class ReactiveAdmittance:
    """Force-threshold backoff and a single timed regrasp without a QP.

    This v4 baseline keeps its own regrasp. It is not one of the five methods
    crossed with `regrasp_mode`.
    """

    V_MAX = .035

    def __init__(self):
        self.home_z = None
        self.regrasp_start = None

    @staticmethod
    def backoff(est):
        """Upward speed proportional to the load above the soft threshold."""
        return .01 * (est.tension_hat_N - 1.4)

    def __call__(self, obs, est, action):
        x, y, z = obs.ee_pose[:3, 3]
        if self.home_z is None:
            self.home_z = z
        if est.regime is RegimeEstimate.SLIP and self.regrasp_start is None:
            self.regrasp_start = obs.timestamp
        # A fixed detour around the nominal vessel, as in the demonstrations.
        lateral = .00125 * exp(-((z - .1124) / .0035)**2)
        jaw = action[3]
        phase = RecoveryAction.TRACK_POLICY
        retry = self.regrasp_start is not None
        if retry and obs.timestamp - self.regrasp_start < .55:
            elapsed = obs.timestamp - self.regrasp_start
            phase = RecoveryAction.REGRASP
            lateral = 0.
            vz = np.clip(30. * (self.home_z + .0014 - z), -.02, .035)
            jaw = .24 if elapsed < .35 else .038
        else:
            # Approach a modest extension. Above the soft force threshold
            # reverse proportionally to excess load, even during a pull.
            extension = obs.visual_edge.stretch_m if retry else self.home_z - z
            target = .0055 if retry else .0072
            vz = max(action[2], 20. * (extension - target))
            if est.tension_hat_N > 1.4:
                phase = RecoveryAction.COMPLIANT_UNLOAD
                vz = max(vz, self.backoff(est))
            if retry:
                jaw = .038
        velocity = np.clip([30. * (lateral - x), -24. * y, vz], -self.V_MAX, self.V_MAX)
        return CBFCommand(
            ee_vel_cmd=velocity, jaw_pos_cmd=jaw, cbf_active=False, slack_used=0.,
            qp_status="no_qp", solve_time_ms=0., h_force=0., h_strain=0., h_nogo=0.,
            safety_tier=SafetyTier.NOMINAL, recovery_action=phase,
            retry_count=int(retry), auto_resume_locked=False)


class SimpleBackoffStop(ReactiveAdmittance):
    """The same force backoff on the shared regrasp, blackout timer and stop.

    The QP runs only for the common protective unload after latching. Before a
    slip this is exactly `ReactiveAdmittance`. Afterwards the shared machinery
    supplies the axial and jaw commands, and the force threshold can still
    reverse the hold.
    """

    def __init__(self, regrasp_mode: RegraspMode = "direct", *, recovery_selector: bool = False,
                 retry_budget: int = MAX_RETRIES):
        super().__init__()
        self.mount = MountTracker()
        self.supervisor = RecoveryMachinery.for_mode(
            _strip_qp(), regrasp_mode, recovery_selector=recovery_selector, retry_budget=retry_budget)

    def operator_reset(self):
        self.supervisor.operator_reset()
        self.mount.reset()
        self.home_z = None

    def __call__(self, obs, est, action, *, unrecoverable_fault=False):
        shared = self.supervisor
        mount = (0., self.mount.update(obs)[1], 0.)
        # The parent runs its own timed regrasp. Hide the slip from it.
        tracking = (replace(est, regime=RegimeEstimate.ELASTIC)
                    if est.regime is RegimeEstimate.SLIP else est)
        command = super().__call__(obs, tracking, action)
        velocity, jaw = command.ee_vel_cmd, command.jaw_pos_cmd
        if shared.site_offset_m:
            # The parent aligns with the middle of the edge.
            velocity[1] = np.clip(-24. * (obs.ee_pose[1, 3] - shared.site_offset_m),
                                  -self.V_MAX, self.V_MAX)
        phase = command.recovery_action
        held = shared.hold(obs, est)
        if held is not None:
            velocity[2], jaw = held
            if phase is RecoveryAction.COMPLIANT_UNLOAD:
                velocity[2] = max(velocity[2], self.backoff(est))
        k = shared.qp.stiffness(est, None)
        valid = shared.accept(obs, est, velocity, jaw, k, mount)
        if (shared.auto_resume_locked or unrecoverable_fault or not valid
                or shared.blackout_expired(obs.timestamp, shared.blind(obs, est))):
            return shared.stop(obs, est, k, mount, invalid=not valid)
        decision = shared.decide(obs, est)
        if decision is RecoveryAction.RASE_STOP_RELEASE:
            return shared.stop(obs, est, k, mount)
        if decision is RecoveryAction.REGRASP:
            # Keep the parent's detour. It fades out above the vessel, where the
            # staged mode waits, and is this method's only vessel limit.
            velocity, jaw = shared.regrasp_motion(obs, velocity)
            velocity = np.clip(velocity, -self.V_MAX, self.V_MAX)
            phase = decision
        shared.last_jaw = jaw
        return replace(command, ee_vel_cmd=velocity, jaw_pos_cmd=jaw, recovery_action=phase,
                       safety_tier=shared.safety_tier, retry_count=shared.retry_count,
                       recovery_strategy=shared.strategy)


class StripController:
    """Express velocity barriers in world coordinates despite a moving pivot.

    `qp_supervisor_direct` and `sensorless_cbf_recovery` are both this class
    with the same estimator and scripted reference. In v4 they differed only in
    the regrasp and the retry budget. With a matched `regrasp_mode` nothing is
    left: they are one controller under two names, and their episodes must be
    identical. Use the duplicate as a determinism check, never as a second
    piece of evidence.

    `registration_mode` sets the pose and the reserve of the vessel barrier.
    `recovery_selector` lets the outcome of each bite choose the next one, in
    place of the same staged regrasp every time.
    """

    HOLD_M = HOLD_M

    def __init__(self, recovery: bool, *, regrasp_mode: RegraspMode | None = None,
                 staged_regrasp: bool | None = None,
                 registration_mode: RegistrationMode = "v4_fixed",
                 recovery_selector: bool = False, retry_budget: int = MAX_RETRIES):
        if staged_regrasp is not None:
            # v4 spelling of the same choice.
            if regrasp_mode is not None:
                raise ValueError("Pass regrasp_mode or staged_regrasp, not both")
            regrasp_mode = "staged" if staged_regrasp else "direct"
        self.qp = _strip_qp()
        self.registration = VesselRegistration(self.qp, registration_mode)
        self.mount = MountTracker()
        if recovery_selector and not recovery:
            raise ValueError("The recovery selector needs a recovery supervisor")
        self.supervisor = (SafetySupervisor.for_mode(
            self.qp, regrasp_mode or "staged", recovery_selector=recovery_selector,
            retry_budget=retry_budget) if recovery else None)
        self.operator_reset()

    def operator_reset(self):
        if self.supervisor is not None:
            self.supervisor.operator_reset()
        self.registration.reset()
        self.mount.reset()
        self.home_z = None
        self.bowing = False
        self.yielded = False

    def __call__(self, obs, est, action, *, unrecoverable_fault=False):
        self.registration.update(obs)
        offset, speed = self.mount.update(obs)
        if self.home_z is None:
            self.home_z = obs.ee_pose[2, 3]
        u = np.array(action[:3], dtype=float)
        # Recenter after clearing the vessel and on the return approach.
        u[0] = -16. * obs.ee_pose[0, 3]
        u[1] = -22. * (offset if self.supervisor is None else offset - self.supervisor.site_offset_m)
        jaw = action[3]
        held = None if self.supervisor is None else self.supervisor.hold(obs, est)
        if held is not None:
            u[2], jaw = held
        elif est.contact_detected:
            # Taper the pull before the hard limits. On stiff tissue aim for
            # just over the 5 mm task extension. Use encoder displacement from
            # the original pinch to avoid chasing sub-pixel optical jitter.
            k = self.qp.stiffness(est, None)
            target = np.clip(2.25 / max(k, 1.), self.HOLD_M, .0105)
            if self.supervisor is not None:
                # A slope change can lag permanent damage. Once visible
                # local elongation reaches 5%, limit working strain to 20%
                # on every tissue type, including nominal tissue.
                edge = obs.visual_edge
                if not edge.occluded and (edge.local_strain or 0.) >= .05:
                    self.bowing = True
                if self.bowing:
                    target = min(target, .20 * self.qp.rest_length_m)
            extension = self.home_z - obs.ee_pose[2, 3]
            u[2] = max(u[2], min(.01, 25. * (extension - target)))
        if est.regime is RegimeEstimate.OCCLUDED:
            # Do not increase load without a fresh view. Relieve excess
            # extension at a rate proportional to the force uncertainty.
            spare = est.strain_hat * self.qp.rest_length_m - self.HOLD_M
            u[2] = max(0., min(.018, 20. * spare, .015 * est.tension_uncertainty_N))
        if self.supervisor is not None:
            self.yielded |= est.regime is RegimeEstimate.YIELD_ONSET
            if self.yielded:
                # Retain the lower traction target after the warning clears.
                # Positive Z unloads the strip. Keep the original pinch.
                k = max(1., self.qp.stiffness(est, None))
                relief = 20. * (est.tension_hat_N - 1.) / k
                u[2] = max(u[2], np.clip(relief, -.005, .015))
                jaw = .038
        mount = (0., speed, 0.)
        if self.supervisor is None:
            cmd = self.qp.solve(obs, est, u, jaw, v_mount=mount)
        else:
            cmd = self.supervisor.step(obs, est, u, jaw, v_mount=mount,
                                       unrecoverable_fault=unrecoverable_fault)
        return cmd
