"""Observation-only task references for the anchored flap."""
from __future__ import annotations

from dataclasses import replace
from math import sin

import numpy as np

from ..contracts import RecoveryAction, RegimeEstimate
from .baselines import CBFNoRecoveryController, FullSafetyRecoveryController
from .cbf_qp import RobustISSfCBFQP, CylinderFixture


class StripController:
    """Express velocity barriers in world coordinates despite a moving pivot."""

    def __init__(self, recovery: bool):
        qp = RobustISSfCBFQP(
            F_max=3.5, K_eff=320., eps_max=.35, strain_reserve_m=.0002,
            alpha_force=12., issf_gain=1e-5,
            # Conservatively extend the bed vessel along Y. Reserve 0.35 mm
            # for the difference between setpoint and measured tip motion.
            fixtures=[CylinderFixture([-.0036, 0., .1124], [0., 1., 0.], .0043 + .00035)])
        self.control = (FullSafetyRecoveryController(
            qp, recovery_time_s=.54, saturation_timeout_s=.20, occlusion_timeout_s=.70,
            regrasp_depth_m=.0014) if recovery else CBFNoRecoveryController(qp))
        self.previous = None
        self.retried = False

    def __call__(self, obs, est, action):
        # Infer lateral base motion from world FK and the Classic shaft
        # length up to the wrist. No injected amplitude or phase is known.
        y = obs.ee_pose[1, 3]
        pivot = y - (obs.joint_pos[2] - .0156) * sin(obs.joint_pos[1])
        if self.previous is None:
            self.center_y = obs.visual_edge.edge_pos_m[1]
            speed = 0.
        else:
            previous, t = self.previous
            speed = (pivot - previous) / (obs.timestamp - t)
        self.previous = pivot, obs.timestamp
        u = action[:3].copy()
        # Recenter after clearing the vessel and on the return approach.
        u[0] = -16. * obs.ee_pose[0, 3]
        u[1] = -22. * (y - self.center_y)
        if abs(y - self.center_y) < .00002 and abs(speed) < .0001:
            u[1] = speed = 0.
        # Respect mount-relative slew limits before fixture projection.
        u[1] = np.clip(u[1], speed - .04, speed + .04)
        jaw = action[3]
        if self.retried:
            # The policy clock has passed the pull chunk. Resume from
            # measured progress instead of extrapolating the MLP in time.
            u[2] = np.clip(24. * (est.strain_hat * .036 - .0052), -.018, .01)
            jaw = .038
        if est.regime is RegimeEstimate.OCCLUDED and not est.contact_detected:
            u[2] = 0.
        if est.regime is RegimeEstimate.YIELD_ONSET:
            u[2] = max(0., u[2])
        cmd = self.control.step(obs, est, u, jaw)
        self.retried |= cmd.recovery_action == RecoveryAction.REGRASP
        # The arm integrates a mount-relative setpoint. Cancel measured
        # support motion even when holding a fixed world pose.
        relative = cmd.ee_vel_cmd.copy()
        relative[1] -= speed
        return replace(cmd, ee_vel_cmd=relative)
