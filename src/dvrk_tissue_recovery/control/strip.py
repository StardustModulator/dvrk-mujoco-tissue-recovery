"""Observation-only task references for the anchored flap."""
from __future__ import annotations

from math import exp, sin

import numpy as np

from ..contracts import CBFCommand, RecoveryAction, RegimeEstimate, SafetyTier
from .cbf_qp import CapsuleFixture, RobustISSfCBFQP
from .safety_fsm import SafetySupervisor

BLACKOUT_TIMEOUT_S = .70


def _strip_qp():
    """The same nominal geometry and isotropic engineering reserve for every QP."""
    return RobustISSfCBFQP(
        F_max=3.5, K_eff=155., eps_max=.35, strain_reserve_m=.0002,
        alpha_force=3., issf_gain=2e-6,
        fixtures=[CapsuleFixture([-.0036, -.021, .1124], [-.0036, .021, .1124], .0043)],
        nogo_reserve_m=0.00050, fixture_dt_s=.01, registration_m=(0., 0., 0.))


class RawBCFilter:
    """Project the unmodified network action, with no task servo or recovery."""

    def __init__(self):
        self.qp = _strip_qp()

    def __call__(self, obs, est, action):
        return self.qp.solve(obs, est, action[:3], action[3])


class ReactiveAdmittance:
    """Force-threshold backoff and a single timed regrasp without a QP."""

    def __init__(self):
        self.home_z = None
        self.regrasp_start = None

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
                vz = max(vz, .01 * (est.tension_hat_N - 1.4))
            if retry:
                jaw = .038
        velocity = np.clip([30. * (lateral - x), -24. * y, vz], -.035, .035)
        return CBFCommand(
            ee_vel_cmd=velocity, jaw_pos_cmd=jaw, cbf_active=False, slack_used=0.,
            qp_status="no_qp", solve_time_ms=0., h_force=0., h_strain=0., h_nogo=0.,
            safety_tier=SafetyTier.NOMINAL, recovery_action=phase,
            retry_count=int(retry), auto_resume_locked=False)


class SimpleBackoffStop(ReactiveAdmittance):
    """One timed retry, with the same blackout timer and latched release."""

    def __init__(self):
        super().__init__()
        self.supervisor = SafetySupervisor(_strip_qp(), occlusion_timeout_s=BLACKOUT_TIMEOUT_S)

    def operator_reset(self):
        self.supervisor.operator_reset()
        self.home_z = self.regrasp_start = None

    def __call__(self, obs, est, action):
        command = super().__call__(obs, est, action)
        return self.supervisor.guard_backoff(obs, est, command)


class StripController:
    """Express velocity barriers in world coordinates despite a moving pivot."""

    # The 0.4 mm reserve over the hold goal covers servo and grasp motion.
    HOLD_M = .0054

    def __init__(self, recovery: bool, *, staged_regrasp: bool = True):
        self.qp = _strip_qp()
        self.staged_regrasp = staged_regrasp
        self.supervisor = None
        if recovery:
            # Match the single attempt of the backoff controller. Repeated
            # loss of the new bite calls for release, not another pull.
            self.supervisor = SafetySupervisor(
                self.qp, max_retries=1 if staged_regrasp else 2,
                recovery_time_s=.64 if staged_regrasp else .54, saturation_timeout_s=.20,
                occlusion_timeout_s=BLACKOUT_TIMEOUT_S,
                regrasp_depth_m=.002 if staged_regrasp else .0014,
                approach_clearance_m=.0055 if staged_regrasp else 0.)
        self.operator_reset()

    def operator_reset(self):
        if self.supervisor is not None:
            self.supervisor.operator_reset()
        self.previous = None
        self.retried = False
        self.bite_z = None
        self.bowing = False
        self.yielded = False

    def __call__(self, obs, est, action, *, unrecoverable_fault=False):
        # Infer lateral base motion from world FK and the Classic shaft
        # length up to the wrist. No injected amplitude or phase is known.
        y = obs.ee_pose[1, 3]
        pivot = y - (obs.joint_pos[2] - .0156) * sin(obs.joint_pos[1])
        if self.previous is None:
            self.center_y = obs.visual_edge.edge_pos_m[1]
            self.home_z = obs.ee_pose[2, 3]
            speed = 0.
        else:
            previous, t = self.previous
            dt = obs.timestamp - t
            speed = (pivot - previous) / dt if dt > 0. else 0.
        u = np.array(action[:3], dtype=float)
        # Recenter after clearing the vessel and on the return approach.
        u[0] = -16. * obs.ee_pose[0, 3]
        u[1] = -22. * (y - self.center_y)
        if abs(y - self.center_y) < .00002 and abs(speed) < .0001:
            u[1] = speed = 0.
        jaw = action[3]
        if self.retried and self.staged_regrasp:
            # Re-zero on leaving the regrasp state. A gentle encoder servo
            # avoids chasing pixel jumps under a marginal pinch. The slip
            # detector and safety barriers still see the moving RGB edge.
            if self.bite_z is None:
                self.bite_z = obs.ee_pose[2, 3]
            extension = self.bite_z - obs.ee_pose[2, 3]
            u[2] = np.clip(20. * (extension - self.HOLD_M), -.012, .01)
            jaw = .038
        elif self.retried:
            u[2] = np.clip(24. * (est.strain_hat * self.qp.rest_length_m - self.HOLD_M), -.018, .01)
            jaw = .038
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
        self.previous = pivot, obs.timestamp
        if cmd.recovery_action == RecoveryAction.REGRASP:
            self.retried = True
            self.bite_z = None
        return cmd
