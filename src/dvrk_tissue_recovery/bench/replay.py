"""Capture real sensorless trials, then photograph a display-only copy of the plant."""
from dataclasses import dataclass

import mujoco as mj
import numpy as np
from PIL import Image

from ..contracts import FaultSpec, RecoveryAction, RegimeEstimate
from ..control import ReleasePhase
from ..control.recovery import BLACKOUT_TIMEOUT_S
from ..sim import GroundTruthEvaluator
from ..sim.scene import build
from .demo import Telemetry
from .harness import run_episode
from .ink import KEEP_OUT_RGBA
from .integration import DEMO_FAULT, TissueEnvironment, controller_factory, estimator_factory

# Just long enough for the protective stop.
BLACKOUT = FaultSpec(visual_occlusion=True, occlusion_start_s=.78,
                     occlusion_duration_s=BLACKOUT_TIMEOUT_S + .02)
DURATION = 2.2
FPS = 60
VIEW_W, VIEW_H = 648, 352
METHOD = "sensorless_cbf_recovery"


@dataclass(frozen=True)
class Exposure(Telemetry):
    qpos: np.ndarray | None = None
    jaw_rad: float = 0.
    clearance_mm: float = 0.
    speed_mm_s: float = 0.
    force_active: bool = False
    vessel_active: bool = False
    blackout: bool = False
    status: str = ""
    speed: float = 1.


class Recorder(GroundTruthEvaluator):
    """Observe the normal evaluator after scoring, with no write to plant or control.

    Sample every 10 physics steps (0.30x), or every 2/5 during the brief
    unload/open motions. The estimate, indicators and commands are held at
    their most recent 100 Hz values. Each exposure has its own physical pose.
    """
    def __init__(self, env):
        super().__init__(env.model, env.data)
        self.frames = []
        self.events = {}
        self.fault = env.faults.spec
        self.command = None
        self.steps = round(env.dt / env.physics_dt)

    def control_tick(self, obs, estimate, cmd, supervisor):
        self.command, self.estimate = cmd, estimate
        self.tick = 0
        self.stride = 10
        time = obs.timestamp
        if self.fault.wet_slip and time + 1e-9 >= self.fault.wet_slip_time_s:
            self.events.setdefault("Friction drop", self.fault.wet_slip_time_s)
        if cmd.cbf_active:
            self.events.setdefault("QP limiting", time)
        if estimate.regime is RegimeEstimate.SLIP:
            self.events.setdefault("Slip detected", time)
        if obs.visual_edge.occluded:
            self.events.setdefault("Blackout", time)
        if cmd.recovery_action is RecoveryAction.REGRASP:
            self.events.setdefault("Regrasp", time)
            self.status = "Slip detected  /  Autonomous regrasp"
        elif cmd.release_phase is ReleasePhase.SAFE_UNLOAD:
            self.events.setdefault("Compliant unload", time)
            self.status = "Phase 1  /  Compliant tension unloading"
            self.stride = 2
        elif cmd.release_phase is ReleasePhase.SAFE_RELEASE_FREEZE:
            if not cmd.auto_resume_locked or np.any(cmd.ee_vel_cmd):
                raise RuntimeError("Expected latched zero tip command during jaw release")
            self.events.setdefault("Jaw release", time)
            if cmd.jaw_pos_cmd >= supervisor.jaw_open_rad and not self.grasped:
                self.events.setdefault("Safe stop latched", time)
                self.status = "Safe stop latched  /  Operator reset required"
            else:
                self.stride = 5
                self.status = "Phase 2  /  Jaw release at zero tip command"
        elif self.recovered:
            self.events.setdefault("Hold recovered", time)
            self.status = "Safe hold recovered"
        elif "Regrasp" in self.events:
            self.status = "Retracting after regrasp"
        elif obs.visual_edge.occluded:
            self.status = "Vision lost  /  Relieving tension"
        else:
            self.status = "Grasping and retracting the flap"
        self._expose()

    def update(self, closing, dt):
        super().update(closing, dt)
        if self.command is not None and dt:
            self.tick += 1
            # The next control callback records the boundary after mj_forward.
            if self.tick < self.steps and self.tick % self.stride == 0:
                self._expose()

    def _expose(self):
        d, est, cmd = self._d, self.estimate, self.command
        jaw = (d.joint("arm/jaw_1").qpos[0] - d.joint("arm/jaw_2").qpos[0]) / 2
        self.frames.append(Exposure(
            time_s=d.time, qpos=d.qpos.copy(), plastic_strain=self.plastic_strain_field(),
            tension_hat_N=est.tension_hat_N, tension_uncertainty_N=est.tension_uncertainty_N,
            traction_N=self.traction_N, force_time_product_Ns=self.force_time_product_Ns,
            h_force=cmd.h_force, h_strain=cmd.h_strain, regime=est.regime,
            safety_tier=cmd.safety_tier, events=tuple(self.events.items()), status=self.status,
            cbf_active=cmd.cbf_active, force_active=cmd.force_barrier_active,
            vessel_active=cmd.nogo_barrier_active, clearance_mm=1000*self.clearance_m,
            speed_mm_s=1000*np.linalg.norm(cmd.ee_vel_cmd), jaw_rad=jaw,
            blackout=self._blackout_start <= d.time+1e-10 < self._blackout_end,
            speed=self.stride*self._m.opt.timestep*FPS))


def _episode(fault):
    adapter = TissueEnvironment(fault, duration_s=DURATION)
    control = controller_factory(METHOD)
    try:
        adapter.env.evaluator = recorder = Recorder(adapter.env)

        def record(obs, estimate, action):
            cmd = control(obs, estimate, action)
            recorder.control_tick(obs, estimate, cmd, control.supervisor)
            return cmd

        result = run_episode(METHOD, "demo", fault, None, adapter, estimator_factory(), record)
    finally:
        adapter.close()
    print(f"{result.steps} control ticks, {len(recorder.frames)} frames, "
          f"{result.extra['qp_failures']} QP failures, {result.extra['interventions']} interventions")
    for label, time in recorder.events.items():
        print(f"{time:.2f} s  {label}")
    if result.nogo_violated or result.plastic_yield_violated or result.extra["qp_failures"]:
        raise RuntimeError(f"Unsafe trial: {result}")
    if fault == DEMO_FAULT and not (result.recovered and recorder.recovered):
        raise RuntimeError("No terminal recovery")
    if fault == BLACKOUT and not (result.true_positive_escalation and
                                  {"Compliant unload", "Jaw release", "Safe stop latched"}
                                  <= recorder.events.keys()):
        raise RuntimeError("Incomplete two-phase release")
    return recorder.frames, control.qp.F_max


def trials():
    return [_episode(fault) for fault in (DEMO_FAULT, BLACKOUT)]


class Cameras:
    """The physical RGB sensor remains on the original model, with its own calibration."""
    def __init__(self):
        m = self.model = build()
        self.data = mj.MjData(m)
        self.options = mj.MjvOption()
        self.options.geomgroup[3] = 0  # collision proxies
        self.options.sitegroup[:] = 0
        m.tex_data.reshape(-1, 3)[:] = (252, 249, 242)  # studio skybox
        m.flex_rgba[0] = (1., .63, .56, 1.)
        m.geom("no_go").rgba[:] = KEEP_OUT_RGBA
        m.vis.headlight.ambient[:] = .26
        m.vis.headlight.diffuse[:] = .17
        m.vis.headlight.specular[:] = .34
        m.light_cutoff[0] = 26
        m.light_diffuse[0] = (.55, .52, .51)
        m.light_diffuse[1] = (.34, .40, .48)
        self.renderer = mj.Renderer(m, height=VIEW_H, width=VIEW_W)

    def _photo(self, azimuth, elevation, center, span, roll, distance, shadow=True):
        cam = mj.MjvCamera()
        cam.distance = distance
        cam.azimuth, cam.elevation = azimuth, elevation
        cam.lookat[:] = center
        self.renderer.update_scene(self.data, camera=cam, scene_option=self.options)
        sc = self.renderer.scene
        sc.flags[mj.mjtRndFlag.mjRND_SHADOW] = shadow
        for eye in sc.camera:
            eye.frustum_top = eye.frustum_near * span / (2*distance)
            eye.frustum_bottom = -eye.frustum_top
            eye.up[:] = eye.up*np.cos(roll) + np.cross(eye.forward, eye.up)*np.sin(roll)
        rgb = self.renderer.render()
        if rgb.std() < 5:
            raise RuntimeError("Blank presentation camera")
        return Image.fromarray(rgb)

    def views(self, exposure):
        self.data.qpos[:] = exposure.qpos
        mj.mj_forward(self.model, self.data)
        detail = None if exposure.blackout else self._photo(
            235, 5, (0, 0, .116), .024, -.58, .056)
        profile = self._photo(138, -13, (0, 0, .126), .078, -.54, .15)
        overview = self._photo(151, -15, (0, .32, -.194), 1.02, .18, 1.45, False)
        return detail, profile.crop((162, 14, 486, 338)), overview.crop((140, 0, 508, 352))
