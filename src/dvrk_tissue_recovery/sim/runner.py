"""Clocked Classic PSM environment with a sensorless CRTK observation boundary."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import mujoco as mj
import numpy as np

from ..contracts import CRTKObservation, FaultSpec, VesselObservation, VisualEdgeObservation
from ..crtk import CRTKArm
from ..perception.rgb_tracker import RGBEdgeTracker, perturb_rgb
from ..perception.vessel_tracker import RGBVesselTracker
from .disturbance import AXIAL, PlantModel, TransmissionDisturbance
from .evaluator import GroundTruthEvaluator, pad_forces
from .faults import FaultInjector
from .kinematics import ARM, DRIVEN, JAW_1, JAW_2, MOUNT, Kinematics, tool_pose
from .scene import CLOSE, OPEN, START, build


class DVRKTissueEnv:
    """Run a 2 kHz plant under a slower command clock (default 100 Hz).

    Commands on `arm` take effect on `step()`. For velocity controllers,
    `step_cartesian_velocity` sends both commands and advances one tick.
    Privileged metrics are accessible separately on `evaluator`.
    """

    def __init__(self, tissue_mode: str = "fast", *, fault_spec: FaultSpec = FaultSpec(),
                 seed: int | None = None, control_dt: float = .01, oracle: bool = False,
                 plant_model: PlantModel = "matched", track_vessel: bool = False,
                 vessel_oracle: bool = False):
        """`track_vessel` publishes a registration from pixels, `vessel_oracle` the truth."""
        self.tissue_mode = tissue_mode
        self.model = m = build(tissue_mode=tissue_mode)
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
        if oracle:
            self._pads = [m.geom(f"arm/pad_{i}").id for i in (1, 2)]
            self._wrench = np.empty(6)
        self.faults = FaultInjector(m, fault_spec)
        self.disturbance = TransmissionDisturbance(m, plant_model=plant_model)
        self._kinematics = Kinematics(m, d)
        self._home = np.array([0., 0., START, 0., 0., 0., OPEN])
        self.arm = CRTKArm(self._kinematics.forward, self._kinematics.inverse,
                           self._home, m.jnt_range[ARM], dt=self.dt, step=self.step,
                           jaw_limits=tuple(m.jnt_range[JAW_1]))
        self._gain = m.actuator_gainprm.copy()
        self._bias = m.actuator_biasprm.copy()
        self._renderer = self._sensor_renderer = None
        self._options = mj.MjvOption()
        self._options.geomgroup[3] = 0
        self._options.sitegroup[:] = 0
        # Freeze the physical sensor's calibration. Demo close-ups may aim the
        # presentation camera elsewhere after construction.
        cam = m.camera("endoscope").id
        mj.mj_forward(m, d)
        self._camera_pos = d.cam_xpos[cam].copy()
        self._camera_axes = d.cam_xmat[cam].reshape(3, 3).copy()
        self._fovy = float(m.cam_fovy[cam])
        self._tracker = RGBEdgeTracker(self._camera_pos, self._camera_axes, self._fovy)
        self._envelope = m.geom("no_go").id
        self.vessel_oracle = vessel_oracle
        self._vessel_tracker = (RGBVesselTracker(self._camera_pos, self._camera_axes, self._fovy)
                                if track_vessel else None)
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
        self.arm.enable()
        self.arm.home()
        m.actuator_gainprm[:] = self._gain
        m.actuator_biasprm[:] = self._bias
        d.qpos[ARM] = self._home[:6]
        d.qpos[JAW_1], d.qpos[JAW_2] = OPEN, -OPEN
        d.ctrl[:] = self._command = d.qpos[DRIVEN].copy()
        # Establish the gravity-settled reference with the blades open.
        mj.mj_step(m, d, nstep=round(.08 / self.physics_dt))
        d.time = 0.
        self.faults.apply(d)
        mj.mj_forward(m, d)
        self.evaluator.reset()
        if self.evaluator.plastic_max != 0.:
            raise RuntimeError("Nonzero plastic strain after reset")
        self._tracker.reset()
        if self._vessel_tracker is not None:
            self._vessel_tracker.reset()
        self._image_rng = np.random.default_rng(np.random.SeedSequence([spec.seed, 1]))
        self._frame_index = -1
        return self._publish_observation()

    def _drive_mode(self, drives: slice, start: np.ndarray, target: np.ndarray,
                    effort: np.ndarray | None) -> None:
        """Switch a bank of position actuators to direct effort or back."""
        m = self.model
        if effort is not None:
            # Keep MJCF force limits active. Never interpolate from radians to Nm.
            m.actuator_gainprm[drives, 0] = 1.
            m.actuator_biasprm[drives] = 0.
            start[drives] = target[drives] = effort
        elif m.actuator_biasprm[drives.start, 1] == 0.:
            m.actuator_gainprm[drives] = self._gain[drives]
            m.actuator_biasprm[drives] = self._bias[drives]
            start[drives] = self.data.qpos[DRIVEN][drives]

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
        # The strip policy was trained within this task-specific pinch range.
        self.arm.jaw.servo_jp(np.clip(jaw_pos_cmd, CLOSE, OPEN))
        return self.step()

    def step(self) -> CRTKObservation:
        """Advance one command interval and publish exactly one new sample."""
        m, d = self.model, self.data
        positions, effort, torque = self.arm._advance()
        # The motor side of the cable. With backlash the shaft side lags it.
        start = self._command.copy()
        target = np.empty(8)
        target[:7] = positions
        target[7] = -positions[6]
        self._drive_mode(slice(0, 6), start, target, effort)
        # Each motor supplies half the generalized torque on mirrored hinges.
        jaw_effort = None if torque is None else np.array([torque / 2, -torque / 2])
        self._drive_mode(slice(6, 8), start, target, jaw_effort)
        closing = positions[6] < .06 if torque is None else torque < 0.
        delta = (target - start) / self._steps
        self._command = start + self._steps * delta
        geared = m.actuator_biasprm[AXIAL, 1] != 0.
        time = d.time
        for i in range(1, self._steps + 1):
            d.ctrl[:] = self.disturbance.transmit(start + i * delta, position_mode=geared)
            self.faults.apply(d)
            d.qfrc_applied[DRIVEN] = (self.faults.drive_load(d)
                                      - self.disturbance.load(d.qvel[DRIVEN]))
            mj.mj_step(m, d)
            self.evaluator.update(closing, self.physics_dt)
        # mj_step integrates qpos after evaluating contacts. Synchronize all
        # derived transforms to the timestamp used for telemetry and rendering.
        self.faults.apply(d)
        mj.mj_forward(m, d)
        # Refresh the current wrench and clearance without integrating twice.
        self.evaluator.update(closing, 0.)
        if (d.warning.number.any() or abs(d.time - time - self.dt) > 1e-9 or
                not all(np.isfinite(x).all() for x in (d.qpos, d.qvel, d.qacc))):
            raise FloatingPointError(f"Unstable simulation at t={d.time}, warnings {d.warning.number}")
        return self._publish_observation()

    def _publish_observation(self) -> CRTKObservation:
        obs = self._observe()
        if self.oracle:
            # Sample the physical pad resultant independently of scoring.
            # The DV5 estimator models the sensor's readout noise.
            force, *_ = pad_forces(self.model, self.data, self._pads, self._wrench)
            obs = replace(obs, oracle_tension_N=force)
        if self.vessel_oracle:
            # The privileged upper bound. It never passes through the tracker.
            obs = replace(obs, oracle_vessel_center_m=self.data.geom_xpos[self._envelope].copy())
        return obs

    def _blackout(self, time: float) -> bool:
        spec = self.faults.spec
        elapsed = time + 1e-12 - spec.occlusion_start_s
        return spec.visual_occlusion and 0 <= elapsed < spec.occlusion_duration_s

    def _vision(self, time: float) -> VisualEdgeObservation:
        # Schedule by simulation time, including an exposure on a shutter
        # transition so even an outage shorter than a frame affects the pixels.
        index = int(time * 30 + 1e-9)
        dark = self._blackout(time)
        if index == self._frame_index and dark == self._dark:
            return self._tracker.sample(time)
        self._frame_index, self._dark = index, dark
        if self._sensor_renderer is None:
            # Size this sensor's framebuffer independently of the video output.
            vis = self.model.vis.global_
            size = vis.offwidth, vis.offheight
            try:
                vis.offwidth, vis.offheight = 192, 144
                self._sensor_renderer = mj.Renderer(self.model, width=192, height=144)
            finally:
                vis.offwidth, vis.offheight = size
            self._sensor_renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        exposure = deepcopy(self._image_rng)
        self.camera_rgb = perturb_rgb(self._render_sensor(), self._image_rng, blackout=dark)
        if self._vessel_tracker is not None:
            # The same exposure and noise without the translucent no-go envelope,
            # which is an overlay that no endoscope would see. The edge tracker
            # keeps its v4 pixels, so registration modes differ in nothing else.
            self.vessel_rgb = perturb_rgb(self._render_sensor(envelope=False), exposure, blackout=dark)
            self._vessel_tracker.update(self.vessel_rgb, time)
        return self._tracker.update(self.camera_rgb, time)

    def _render_sensor(self, *, envelope: bool = True) -> np.ndarray:
        renderer = self._sensor_renderer
        renderer.update_scene(self.data, camera="endoscope", scene_option=self._options)
        for view in renderer.scene.camera:
            view.pos[:] = self._camera_pos
            view.up[:] = self._camera_axes[:, 1]
            view.forward[:] = -self._camera_axes[:, 2]
            view.frustum_top = view.frustum_near * np.tan(np.deg2rad(self._fovy) / 2)
            view.frustum_bottom = -view.frustum_top
        if not envelope:
            for geom in renderer.scene.geoms[:renderer.scene.ngeom]:
                if geom.objtype == mj.mjtObj.mjOBJ_GEOM and geom.objid == self._envelope:
                    geom.rgba[3] = 0.
        return renderer.render()

    def _registration(self, time: float) -> VesselObservation | None:
        return None if self._vessel_tracker is None else self._vessel_tracker.sample(time)

    def _observe(self) -> CRTKObservation:
        m, d = self.model, self.data
        pose = tool_pose(m, d)
        jac = self._kinematics.jacobian(d, pose)
        base = np.eye(4)
        base[:3, :3] = d.xmat[m.body("trocar").id].reshape(3, 3)
        base[:3, 3] = d.xpos[m.body("trocar").id]
        base_twist = np.zeros(6)
        base_twist[1] = d.qvel[MOUNT]

        # One conjugate pair for the mirrored hinges: angle = (q1-q2)/2,
        # torque = tau1-tau2. Motor samples are latched for all CRTK getters.
        motor = self.disturbance.sample(d.actuator_force)
        self.arm._publish(np.r_[d.qpos[ARM], (d.qpos[JAW_1] - d.qpos[JAW_2]) / 2],
                          np.r_[d.qvel[ARM], (d.qvel[JAW_1] - d.qvel[JAW_2]) / 2],
                          np.r_[motor[:6], motor[6] - motor[7]], d.time, pose, base, jac, base_twist)
        jp, jv, jf, time = self.arm.measured_js()
        jaw, speed, effort, _ = self.arm.jaw.measured_js()

        visual = self._vision(time)
        return CRTKObservation(time, jp, jv, jf, self.arm.measured_cp(False),
                               self.arm.measured_cv(False),
                               float(jaw[0]), float(speed[0]), float(effort[0]), visual,
                               vessel=self._registration(time))

    def render_rgb(self, width: int = 640, height: int = 480) -> np.ndarray:
        """Return the latest 192×144 sensor image or render a presentation view."""
        if (width, height) == (192, 144):
            return self.camera_rgb.copy()
        if self._renderer is None or (self._renderer.width, self._renderer.height) != (width, height):
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mj.Renderer(self.model, width=width, height=height)
        if self._blackout(self.data.time):
            return np.zeros((height, width, 3), dtype=np.uint8)
        self._renderer.update_scene(self.data, camera="endoscope", scene_option=self._options)
        return self._renderer.render()

    def render(self, width: int = 640, height: int = 480) -> tuple[np.ndarray, np.ndarray]:
        """Synchronized RGB and dimensionless strain grid from free to pinned edge."""
        return self.render_rgb(width, height), self.evaluator.plastic_strain_field()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._sensor_renderer is not None:
            self._sensor_renderer.close()
            self._sensor_renderer = None
