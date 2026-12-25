"""Observation-only task references for the anchored flap."""
from __future__ import annotations

from math import sin

import numpy as np

from ..contracts import RecoveryAction, RegimeEstimate
from .cbf_qp import CapsuleFixture, RobustISSfCBFQP
from .safety_fsm import SafetySupervisor


class StripController:
    """Express velocity barriers in world coordinates despite a moving pivot."""

    # The 0.4 mm reserve over the hold goal covers servo and grasp motion.
    HOLD_M = .0054

    def __init__(self, recovery: bool):
        # Use the task's physical ceiling on the upper force bound. The
        # slower force rate limits approach even before the bound is tight.
        self.qp = RobustISSfCBFQP(
            F_max=3.5, K_eff=155., eps_max=.35, strain_reserve_m=.0002,
            alpha_force=3., issf_gain=2e-6,
            # The capsule can be misregistered by 0.32 mm along world X.
            # In addition to the nominal rate constraint, project closing
            # motion through the 100 Hz sample and servo interpolation.
            fixtures=[CapsuleFixture([-.0036, -.021, .1124], [-.0036, .021, .1124], .0043)],
            nogo_reserve_m=.00035, fixture_dt_s=.01, registration_m=(.00032, 0., 0.))
        self.supervisor = (SafetySupervisor(
            self.qp, recovery_time_s=.54, saturation_timeout_s=.20, occlusion_timeout_s=.70,
            regrasp_depth_m=.0014) if recovery else None)
        self.operator_reset()

    def operator_reset(self):
        if self.supervisor is not None:
            self.supervisor.operator_reset()
        self.previous = None
        self.retried = False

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
        u = action[:3].copy()
        # Recenter after clearing the vessel and on the return approach.
        u[0] = -16. * obs.ee_pose[0, 3]
        u[1] = -22. * (y - self.center_y)
        if abs(y - self.center_y) < .00002 and abs(speed) < .0001:
            u[1] = speed = 0.
        jaw = action[3]
        if self.retried:
            # The deeper bite after a slip lies outside the BC demonstrations.
            u[2] = np.clip(24. * (est.strain_hat * self.qp.rest_length_m - self.HOLD_M), -.018, .01)
            jaw = .038
        elif est.contact_detected:
            # Taper the pull before the hard limits. On stiff tissue aim for
            # just over the 5 mm task extension. Use encoder displacement from
            # the original pinch to avoid chasing sub-pixel optical jitter.
            k = self.qp.stiffness(est, None)
            target = np.clip(2.25 / max(k, 1.), self.HOLD_M, .0105)
            extension = self.home_z - obs.ee_pose[2, 3]
            u[2] = max(u[2], min(.01, 25. * (extension - target)))
        if est.regime is RegimeEstimate.OCCLUDED:
            # Do not increase load without a fresh view. Relieve excess
            # extension at a rate proportional to the force uncertainty.
            spare = est.strain_hat * self.qp.rest_length_m - self.HOLD_M
            u[2] = max(0., min(.018, 20. * spare, .015 * est.tension_uncertainty_N))
        if est.regime is RegimeEstimate.YIELD_ONSET:
            u[2] = max(0., u[2])
        mount = (0., speed, 0.)
        if self.supervisor is None:
            cmd = self.qp.solve(obs, est, u, jaw, v_mount=mount)
        else:
            cmd = self.supervisor.step(obs, est, u, jaw, v_mount=mount,
                                       unrecoverable_fault=unrecoverable_fault)
        self.previous = pivot, obs.timestamp
        self.retried |= cmd.recovery_action == RecoveryAction.REGRASP
        return cmd
