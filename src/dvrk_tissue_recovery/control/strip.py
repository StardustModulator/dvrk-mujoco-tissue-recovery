"""Observation-only task references for the anchored flap."""
from __future__ import annotations

from dataclasses import replace
from math import sin

import numpy as np

from ..contracts import EstimatorOutput, RecoveryAction, RegimeEstimate
from .cbf_qp import CapsuleFixture, RobustISSfCBFQP
from .safety_fsm import SafetySupervisor


class StripController:
    """Express velocity barriers in world coordinates despite a moving pivot."""

    def __init__(self, recovery: bool):
        self.qp = RobustISSfCBFQP(
            F_max=2.4, eps_max=.35, strain_reserve_m=.0002,
            alpha_force=12., issf_gain=4.2e-5,
            # Exact bed "no_go" capsule in scene.xml plus a separate
            # tracking reserve for setpoint-to-tip lag.
            fixtures=[CapsuleFixture([-.0036, -.021, .1124], [-.0036, .021, .1124], .0043)],
            nogo_reserve_m=.00035)
        self.supervisor = (SafetySupervisor(
            self.qp, recovery_time_s=.54, saturation_timeout_s=.20, occlusion_timeout_s=.70,
            regrasp_depth_m=.0014) if recovery else None)
        self.operator_reset()

    def operator_reset(self):
        if self.supervisor is not None:
            self.supervisor.operator_reset()
        self.previous = None
        self.retried = False
        self._sum_xf = self._sum_xx = 0.

    def _load(self, obs, est: EstimatorOutput) -> tuple[EstimatorOutput, float]:
        """Use the estimator's K and interval directly when both are available."""
        measured = getattr(est, "K_hat_N_per_m", 0.)
        if measured != 0.:
            return est, measured

        # Legacy optical prior F = K0 x (1 + 1.5 e + 0.5 e²), e = x/L.
        # Identify K0 from the axial drive's tracking error during steady
        # loading. The Classic insertion servo has kp=5000, kv=60, with
        # 5 Ns/m viscous damping and ~1.1 N sliding losses during a pull.
        e = max(0., est.strain_hat)
        x = self.qp.rest_length_m * e * (1. + 1.5 * e + .5 * e**2)
        speed = -obs.ee_vel[2]
        if not est.contact_detected:
            self._sum_xf = self._sum_xx = 0.
        elastic = (est.contact_detected and est.regime is RegimeEstimate.ELASTIC
                   and not obs.visual_edge.occluded and not self.retried)
        if elastic and .010 < speed < .030 and x > .003:
            load = 5000. * (obs.ee_pose[2, 3] - self._target_z) - 65. * speed - 1.1
            if load > 0.:
                self._sum_xf += x * load
                self._sum_xx += x**2
        # Require at least the information in four 5 mm samples. A deeper
        # regrasp changes the relation between edge travel and drive lag.
        fitted = self._sum_xx >= 4 * .005**2
        if fitted:
            k0 = self._sum_xf / self._sum_xx
        else:
            # Regularize with a 1 mm observation at the small-strain prior.
            k0 = (est.tension_hat_N * x + 136. * .001**2) / (x**2 + .001**2)

        if est.contact_detected and est.tension_uncertainty_N > .06:
            if fitted and elastic:
                # Replace only the legacy 20% material prior. Budget 60 mN
                # plus 3% for fit residuals and all upward discrepancy.
                delta = max(.06, est.tension_uncertainty_N - .20 * 136. * x) + .03 * k0 * x
                delta += max(0., k0 * x - est.tension_hat_N)
            else:
                # Before identification, cover the benchmark's +60% shift.
                # Do not narrow an outage interval or a new pinch.
                delta = max(est.tension_uncertainty_N, .06 + .60 * 136. * x)
            est = replace(est, tension_uncertainty_N=delta)
        return est, k0 * (1. + 3. * e + 1.5 * e**2)

    def __call__(self, obs, est, action, *, unrecoverable_fault=False):
        # Infer lateral base motion from world FK and the Classic shaft
        # length up to the wrist. No injected amplitude or phase is known.
        y = obs.ee_pose[1, 3]
        pivot = y - (obs.joint_pos[2] - .0156) * sin(obs.joint_pos[1])
        if self.previous is None:
            self.center_y = obs.visual_edge.edge_pos_m[1]
            self._target_z = obs.ee_pose[2, 3]
            speed = 0.
        else:
            previous, t, vz = self.previous
            dt = obs.timestamp - t
            speed = (pivot - previous) / dt if dt > 0. else 0.
            self._target_z += dt * vz
        u = action[:3].copy()
        # Recenter after clearing the vessel and on the return approach.
        u[0] = -16. * obs.ee_pose[0, 3]
        u[1] = -22. * (y - self.center_y)
        if abs(y - self.center_y) < .00002 and abs(speed) < .0001:
            u[1] = speed = 0.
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
        mount = (0., speed, 0.)
        est, k = self._load(obs, est)
        if self.supervisor is None:
            cmd = self.qp.solve(obs, est, u, jaw, K_eff=k, v_mount=mount)
        else:
            cmd = self.supervisor.step(obs, est, u, jaw, K_eff=k, v_mount=mount,
                                       unrecoverable_fault=unrecoverable_fault)
        self.previous = pivot, obs.timestamp, cmd.ee_vel_cmd[2]
        self.retried |= cmd.recovery_action == RecoveryAction.REGRASP
        return cmd
