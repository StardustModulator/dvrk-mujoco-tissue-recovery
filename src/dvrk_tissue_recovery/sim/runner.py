"""Clocked Classic PSM environment with a sensorless CRTK observation boundary."""
from __future__ import annotations

from dataclasses import replace

import mujoco as mj
import numpy as np

from ..assets import SCENE, TISSUE_FAST, tissue_path
from ..contracts import CRTKObservation, FaultSpec, VisualEdgeObservation
from ..crtk import CRTKArm
from ..scene import CLOSE, OPEN, START
from .disturbance import TransmissionDisturbance
from .evaluator import GroundTruthEvaluator
from .faults import FaultInjector
from .kinematics import ARM, DRIVEN, JAW_1, JAW_2, MOUNT, Kinematics, tool_pose


class DVRKTissueEnv:
    """Run a 2 kHz plant under a slower command clock (default 100 Hz).

    Commands on `arm` take effect on `step()`. For velocity controllers,
    `step_cartesian_velocity` sends both commands and advances one tick.
    Privileged metrics are accessible separately on `evaluator`.
    """

    def __init__(self, tissue_mode: str = "fast", *, fault_spec: FaultSpec = FaultSpec(),
                 seed: int | None = None, control_dt: float = .01, oracle: bool = False):
        # Override only the tissue include in MuJoCo's in-memory file system.
        tissue = tissue_path(tissue_mode)
        self.tissue_mode = tissue_mode
        self.model = m = mj.MjModel.from_xml_path(
            str(SCENE), assets={TISSUE_FAST.name: tissue.read_bytes()})
        if (m.joint("mount_y").id != MOUNT or
                not np.array_equal(m.actuator_trnid[:, 0], np.arange(DRIVEN.start, DRIVEN.stop))):
            raise ValueError("Expected mount slide followed by eight Classic drives")
        self.data = d = mj.MjData(m)
        self.physics_dt = m.opt.timestep
        self._steps = round(control_dt / self.physics_dt)
        self.dt = self._steps * self.physics_dt
        if self._steps < 1 or not np.isclose(control_dt, self.dt, atol=1e-12, rtol=0):
            raise ValueError("control_dt must be a positive multiple of the physics step")
        self.oracle = oracle
        self.faults = FaultInjector(m, fault_spec)
        self.disturbance = TransmissionDisturbance(m)
        self._kinematics = Kinematics(m, d)
        self._home = np.array([0., 0., START, 0., 0., 0., OPEN])
        self.arm = CRTKArm(self._kinematics.forward, self._kinematics.inverse,
                           self._home, m.jnt_range[ARM])
        self._jaw_gain = m.actuator_gainprm[6:].copy()
        self._jaw_bias = m.actuator_biasprm[6:].copy()
        self._renderer = None
        self.evaluator = GroundTruthEvaluator(m, d)
        self.reset(seed=seed)

    def reset(self, fault_spec: FaultSpec | None = None, *, seed: int | None = None
              ) -> CRTKObservation:
        spec = fault_spec if fault_spec is not None else self.faults.spec
        if seed is not None:
            spec = replace(spec, seed=seed)
        self.faults.reset(spec)
        self.disturbance.reset(spec.seed)
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        d.plastic.fill(0.)
        self.arm.enable()
        self.arm.home()
        self._jaw_mode(None)
        d.qpos[ARM] = self._home[:6]
        d.qpos[JAW_1], d.qpos[JAW_2] = OPEN, -OPEN
        d.ctrl[:] = d.qpos[DRIVEN]
        # Establish the gravity-settled reference with the blades open.
        mj.mj_step(m, d, nstep=round(.08 / self.physics_dt))
        d.time = 0.
        self.faults.apply(d)
        mj.mj_forward(m, d)
        self.evaluator.reset()
        if self.evaluator.plastic_max != 0.:
            raise RuntimeError("Nonzero plastic strain after reset")
        self._edge = self.evaluator.rest_edge.copy()
        self._gauge0 = self._edge_gaps()
        return self._observe()

    def _jaw_mode(self, torque: float | None) -> None:
        m = self.model
        if torque is None:
            m.actuator_gainprm[6:] = self._jaw_gain
            m.actuator_biasprm[6:] = self._jaw_bias
        else:
            # Each physical motor supplies half the generalized opening torque.
            # The MJCF actuator force limits remain active in both modes.
            m.actuator_gainprm[6:, 0] = 1.
            m.actuator_biasprm[6:] = 0.

    def step_cartesian_velocity(self, ee_vel_cmd: np.ndarray, jaw_pos_cmd: float
                                ) -> CRTKObservation:
        """Integrate mount-relative velocity in world axes at fixed orientation."""
        velocity = np.asarray(ee_vel_cmd, dtype=float)
        if velocity.shape != (3,) or not np.isfinite(velocity).all():
            raise ValueError("Expected three finite Cartesian velocity components")
        # Integrate from the setpoint so cable friction cannot stall a slow ramp.
        cp, _ = self.arm.setpoint_cp()
        cp[:3, 3] += self.dt * velocity
        self.arm.servo_cp(cp)
        self.arm.jaw.servo_jp(jaw_pos_cmd)
        return self.step()

    def step(self) -> CRTKObservation:
        """Advance one command interval and publish exactly one new sample."""
        m, d = self.model, self.data
        start = d.ctrl.copy()
        target = np.empty(8)
        target[:6] = self.arm.setpoint_js()[0]
        torque = self.arm._jaw_torque
        was_position = m.actuator_biasprm[6, 1] != 0.
        self._jaw_mode(torque)
        if torque is None:
            if not was_position:
                start[6:] = d.qpos[JAW_1:JAW_2 + 1]
            # Saturate virtual negative closure and wide opening at the verified
            # Gate 0 drive targets. Both hinges remain free to deflect on contact.
            angle = np.clip(self.arm.jaw.setpoint_js()[0][0], CLOSE, OPEN)
            target[6:] = angle, -angle
            closing = angle < .06
        else:
            target[6:] = torque / 2, -torque / 2
            start[6:] = target[6:]
            closing = torque < 0.
        delta = (target - start) / self._steps
        time = d.time
        for i in range(1, self._steps + 1):
            d.ctrl[:] = start + i * delta
            self.faults.apply(d)
            d.qfrc_applied[DRIVEN] = -self.disturbance.load(d.qvel[DRIVEN])
            mj.mj_step(m, d)
            self.evaluator.update(closing, self.physics_dt)
        # mj_step integrates qpos after evaluating contacts. Synchronize all
        # derived transforms to the timestamp used for telemetry and rendering.
        self.faults.apply(d)
        mj.mj_forward(m, d)
        # Refresh the current wrench and clearance without integrating twice.
        self.evaluator.update(closing, 0.)
        if (d.warning.number.any() or abs(d.time - time - self.dt) > 1e-9 or
                not all(np.isfinite(x).all() for x in (d.qpos, d.qvel, d.qacc, d.plastic))):
            raise FloatingPointError(f"Unstable simulation at t={d.time}, warnings {d.warning.number}")
        return self._observe()

    def _edge_gaps(self):
        # Five visible pairs of landmarks across the width, one row apart.
        free = self.evaluator.free
        return np.linalg.norm(self.data.flexvert_xpos[free + 1]
                              - self.data.flexvert_xpos[free], axis=1)

    def _observe(self) -> CRTKObservation:
        m, d = self.model, self.data
        pose = tool_pose(m, d)
        jac = self._kinematics.jacobian(d, pose)
        base = np.eye(4)
        base[:3, :3] = d.xmat[m.body("trocar").id].reshape(3, 3)
        base[:3, 3] = d.xpos[m.body("trocar").id]
        ee_vel = jac @ d.qvel[ARM]
        ee_vel[1] += d.qvel[MOUNT]

        # One conjugate pair for the mirrored hinges: angle = (q1-q2)/2,
        # torque = tau1-tau2. Motor samples are latched for all CRTK getters.
        motor = self.disturbance.sample(d.actuator_force)
        self.arm._publish(np.r_[d.qpos[ARM], (d.qpos[JAW_1] - d.qpos[JAW_2]) / 2],
                          np.r_[d.qvel[ARM], (d.qvel[JAW_1] - d.qvel[JAW_2]) / 2],
                          np.r_[motor[:6], motor[6] - motor[7]], d.time, pose, base, jac)
        jp, jv, jf, time = self.arm.measured_js()
        jaw, speed, effort, _ = self.arm.jaw.measured_js()

        # Synthetic endoscopic edge tracker with 20 µm spatial quantization.
        # No contact forces or plastic-state values enter the visual channel.
        rest = self.evaluator.rest_edge
        edge = rest + np.round((self.evaluator.edge_position() - rest) / .00002) * .00002
        gap_change = np.round((self._edge_gaps() - self._gauge0) / .00002) * .00002
        visual = self.faults.visual(VisualEdgeObservation(
            time, edge, (edge - self._edge) / self.dt, float(rest[2] - edge[2]),
            local_strain=float(np.max(gap_change / self._gauge0))))
        self._edge = edge.copy()
        return CRTKObservation(time, jp, jv, jf, self.arm.measured_cp()[0], ee_vel,
                               float(jaw[0]), float(speed[0]), float(effort[0]), visual,
                               self.evaluator.traction_N if self.oracle else None)

    def render_rgb(self, width: int = 640, height: int = 480) -> np.ndarray:
        """Offscreen endoscope RGB, with collision envelopes hidden."""
        if self._renderer is None or (self._renderer.width, self._renderer.height) != (width, height):
            self.close()
            self._renderer = mj.Renderer(self.model, width=width, height=height)
        options = mj.MjvOption()
        options.geomgroup[3] = 0
        options.sitegroup[:] = 0
        self._renderer.update_scene(self.data, camera="endoscope", scene_option=options)
        return self._renderer.render()

    def render(self, width: int = 640, height: int = 480) -> tuple[np.ndarray, np.ndarray]:
        """Synchronized RGB and dimensionless strain grid from free to pinned edge."""
        return self.render_rgb(width, height), self.evaluator.plastic_strain_field()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
