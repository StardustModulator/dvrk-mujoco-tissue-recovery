"""Contact-only experiments. No changes to state after the initial pose."""
import time

import mujoco as mj
import numpy as np

from .arm import RATIOS, check_structure, equality_counts, require
from .scene import CLOSE, DROP_AT, OPEN, START, WET, build
from .sim.evaluator import pad_forces, vessel_clearance
from .sim.kinematics import DRIVEN, JAW_1, JAW_2

MODES = ("elastic", "slip", "plastic")
PENETRATION_LIMIT_MM = .18
ELASTIC_STROKE = .0132
PLASTIC_STROKE = .019
STATE = mj.mjtState.mjSTATE_INTEGRATION


def plastic_strain_max(plastic, length2):
    """Stretch plasticity stores one squared-length change per triangle edge."""
    ratio = 1 + plastic/length2
    require(ratio.min() > 0, "Invalid plastic rest length")
    return float(np.max(np.abs(np.sqrt(ratio) - 1)))


def check_plastic_units():
    """Validate the strain decoder on an isolated, freely relaxing triangle."""
    raw = []
    errors = []
    for scale in (1, 2):
        m = mj.MjModel.from_xml_string(f"""
        <mujoco>
          <option integrator="discrete" timestep=".0005" gravity="0 0 0"/>
          <worldbody>
            <flexcomp name="coupon" type="direct" dim="2" element="0 1 2"
                      point="0 0 0 .0018 0 0 0 .00077 0" scale="{scale} {scale} {scale}"
                      mass=".000003" radius=".0003">
              <elasticity young="30000" poisson=".3" damping=".005"
                          thickness=".00074" elastic2d="both" yield=".4 0"/>
            </flexcomp>
          </worldbody>
        </mujoco>""")
        d = mj.MjData(m)
        # Initial displacement only in this isolated units test.
        d.qpos[3] = .7 * .0018 * scale
        mj.mj_step(m, d, nstep=1000)
        edges = m.flex_elemedge
        rest = m.flexedge_length0[edges]
        measured = d.flexedge_length[edges]/rest - 1
        decoded = np.sqrt(1 + d.plastic/rest**2) - 1
        errors.append(float(abs(decoded - measured).max()))
        raw.append(float(abs(d.plastic).max()))
        require(not d.warning.number.any() and raw[-1] > 0 and errors[-1] < 1e-5,
                "Plastic state fails the unloaded edge-length test")
    require(abs(raw[1]/raw[0] - 4) < 1e-5, "Expected squared-length scaling")
    return dict(scale_factors=[1, 2], peak_raw_m2=raw, raw_ratio=raw[1]/raw[0],
                max_abs_strain_errors=errors)


class Trial:
    def __init__(self, specimen, mode, detailed=False, tissue_mode="fast", wet_mu=WET):
        require(mode in MODES, f"Unknown experiment {mode}")
        self.mode = mode
        self.wet_mu = wet_mu
        self.specimen = specimen
        self.detailed = detailed
        self.m = m = build(specimen, tissue_mode)
        self.d = d = mj.MjData(m)
        self.pads = check_structure(m)
        self.jaws = m.geom_bodyid[self.pads]
        self.dt = m.opt.timestep
        self.zone = m.geom("no_go").id
        require(m.geom_type[self.zone] == mj.mjtGeom.mjGEOM_CAPSULE, "Expected a capsule vessel")
        require(m.opt.cone == mj.mjtCone.mjCONE_ELLIPTIC, "Expected elliptic friction")
        pins = np.flatnonzero(m.flex_vertbodyid == 0)
        ny = pins[0] + 1
        self.free = np.arange(0, m.nflexvert, ny)
        self.center = self.free[len(self.free)//2]
        require(np.array_equal(pins, self.free + ny-1), "Only the top row may be pinned")
        self.length2 = m.flexedge_length0[m.flex_elemedge]**2
        d.qpos[3] = START
        d.qpos[JAW_1:JAW_2+1] = OPEN, -OPEN
        d.ctrl[:] = d.qpos[DRIVEN]
        mj.mj_forward(m, d)
        self.rest = self.edge_z()
        self.step_count = 0
        self.nan_or_inf = False
        self.max_pen = self.max_plastic = self.max_raw = self.max_mimic = self.max_vel = 0.
        self.peak_force = np.zeros(2)
        self.force6 = np.empty(6)
        self.trace = []
        self.frames = {}
        self.samples = {}
        self.last_contact = None
        self.first_yield = None
        self.bilateral = []
        self.hold_wall = 0.
        self.hold_steps = 0
        self.hold_forces = []
        self.hold_traction = []
        self.min_clearance = vessel_clearance(m, d, self.zone)
        self.peak_traction = self.max_drift = 0.
        self.relaxation = []
        self.mu_after_drop = None

    def edge_z(self):
        return float(self.d.flexvert_xpos[self.center, 2])

    def marker(self):
        # Project the same material point into each *rotating* jaw frame.
        d = self.d
        delta = d.flexvert_xpos[self.center] - d.xpos[self.jaws]
        return float(1000 * np.sum(delta*d.xmat[self.jaws, 1::3], axis=1).mean())

    def contacts(self):
        m, d = self.m, self.d
        for c in d.contact:
            require(0 in c.flex and max(c.geom) in self.pads, f"Unexpected collision {c.geom}")
            self.max_pen = max(self.max_pen, -1000*c.dist)
            if "before_drop" in self.samples:
                self.mu_after_drop = float(c.friction[0])
            require(abs(c.friction[0]-m.flex_friction[0, 0]) < 1e-8, "Wrong contact friction")
        return pad_forces(m, d, self.pads, self.force6)

    def observe(self, phase):
        d = self.d
        self.step_count += 1
        self.nan_or_inf = not all(np.isfinite(x).all() for x in (
            d.qpos, d.qvel, d.qacc, d.flexvert_xpos, d.plastic, d.efc_force))
        require(not self.nan_or_inf and not d.warning.number.any()
                and abs(d.time-self.step_count*self.dt) < 1e-8,
                f"Nonfinite state, warning {d.warning.number} or reset at step {self.step_count}")
        self.max_mimic = max(self.max_mimic, np.abs(d.qpos[9:14] - RATIOS*d.qpos[2]).max())
        self.max_vel = max(self.max_vel, np.abs(d.qvel).max())
        self.max_raw = max(self.max_raw, d.plastic.max())
        self.max_plastic = max(self.max_plastic, plastic_strain_max(d.plastic, self.length2))
        if self.first_yield is None and self.max_plastic > .001:
            self.first_yield = dict(time_s=d.time, extension_mm=1000*(self.rest-self.edge_z()))
        self.traction, self.normals, self.tangents, self.counts = self.contacts()
        self.peak_force = np.maximum(self.peak_force, self.normals)
        self.peak_traction = max(self.peak_traction, self.traction)
        self.clearance = vessel_clearance(self.m, d, self.zone)
        self.min_clearance = min(self.min_clearance, self.clearance)
        require(self.max_pen < PENETRATION_LIMIT_MM and self.max_mimic < 1e-4 and
                self.max_vel < 10 and self.peak_force.max() <= 8,
                f"Unstable at {d.time}s, pen={self.max_pen}, peak={self.peak_force}, v={self.max_vel}")
        if phase in ("pull", "hold"):
            if "before_drop" not in self.samples:
                self.bilateral.append(bool(np.all(self.normals > .001)))
                drift = self.marker() - self.samples["pinch"]["marker_in_jaws_mm"]
                self.max_drift = max(self.max_drift, abs(drift))
            elif d.ncon:
                self.last_contact = (d.time, self.marker())
        if phase == "hold":
            self.hold_forces.append(self.normals)
            self.hold_traction.append(self.traction)
        if phase == "relax":
            self.relaxation.append(1000*(self.rest-self.edge_z()))
        if self.detailed and self.step_count % 50 == 0:
            self.trace.append(self.measure(phase))

    def measure(self, phase):
        d = self.d
        return dict(phase=phase, time_s=d.time, extension_mm=1000*(self.rest-self.edge_z()),
                    retraction_mm=1000*(START-d.qpos[3]), marker_in_jaws_mm=self.marker(),
                    jaw_rad=d.qpos[JAW_1:JAW_2+1].tolist(), target_rad=float(d.ctrl[6]),
                    jaw_torque_Nm=d.actuator_force[6:8].tolist(),
                    traction_N=self.traction, clearance_mm=1000*self.clearance,
                    contacts=self.counts, normal_N=self.normals.tolist(),
                    tangent_N=self.tangents.tolist(), mu=float(self.m.flex_friction[0, 0]),
                    penetration_mm=max(0., -1000*d.contact.dist.min()) if d.ncon else 0.,
                    plastic_max_raw_m2=float(d.plastic.max()),
                    plastic_max=plastic_strain_max(d.plastic, self.length2))

    def snapshot(self, phase):
        self.samples[phase] = self.measure(phase)
        if self.detailed and phase in ("settle", "pinch", "before_drop", "hold", "relax"):
            buf = np.empty(mj.mj_stateSize(self.m, STATE))
            mj.mj_getState(self.m, self.d, buf, STATE)
            self.frames[phase] = buf

    def advance(self, phase, seconds, stroke=0.):
        m, d = self.m, self.d
        steps = round(seconds/self.dt)
        for k in range(steps):
            u = .5 - .5*np.cos(np.pi*(k+1)/steps)
            if phase in ("close", "release"):
                angle = OPEN + (CLOSE-OPEN)*(u if phase == "close" else 1-u)
                d.ctrl[6:8] = angle, -angle
            if phase == "pull":
                d.ctrl[2] = START - stroke*u
                if self.mode == "slip" and stroke*u > DROP_AT and "before_drop" not in self.samples:
                    self.snapshot("before_drop")
                    # The sheet has higher contact priority. No change to drive or load.
                    m.flex_friction[0, 0] = self.wet_mu
            if phase == "hold":
                start = time.perf_counter()
            mj.mj_step(m, d)
            if phase == "hold":
                self.hold_wall += time.perf_counter() - start
                self.hold_steps += 1
            self.observe(phase)
        if phase == "settle":
            self.rest = self.edge_z()
        self.snapshot(phase)

    def run(self):
        self.advance("settle", .08)
        self.advance("close", .15)
        self.advance("pinch", .06)
        self.advance("pull", .50, PLASTIC_STROKE if self.mode == "plastic" else ELASTIC_STROKE)
        self.advance("hold", .12)
        self.advance("release", .20)
        self.advance("relax", .25)
        return self.evaluate()

    def evaluate(self):
        s = self.samples
        pinch, hold, relax = s["pinch"], s["hold"], s["relax"]
        extension = hold["extension_mm"]
        residual = relax["extension_mm"]
        bilateral = np.mean(self.bilateral)
        hold_sps = self.hold_steps/self.hold_wall
        late_motion = float(np.ptp(self.relaxation[-round(.1/self.dt):]))
        tests = dict(settled=late_motion < .1, initially_free=sum(s["settle"]["contacts"]) == 0,
                     pinch=all(3 <= f <= 8 for f in pinch["normal_N"]),
                     bounded_penetration=self.max_pen < PENETRATION_LIMIT_MM,
                     bilateral_pull=bilateral > .98,
                     released=sum(relax["contacts"]) == 0 and min(map(abs, relax["jaw_rad"])) > .2)
        metrics = dict(steps=self.step_count, nan_or_inf=self.nan_or_inf, warnings=int(self.d.warning.number.sum()),
                       equalities=equality_counts(self.m), min_clearance_mm=1000*self.min_clearance,
                       peak_traction_N=self.peak_traction, hold_traction_N=float(np.mean(self.hold_traction)),
                       peak_normal_N=self.peak_force.tolist(), max_penetration_mm=self.max_pen,
                       max_abs_qvel=self.max_vel, max_mimic_rad=self.max_mimic,
                       plastic_max_raw_m2=self.max_raw, plastic_max=self.max_plastic,
                       first_yield=self.first_yield, residual_mm=residual, final_100ms_range_mm=late_motion,
                       bilateral_pull_fraction=bilateral, hold_steps=self.hold_steps,
                       hold_wall_s=self.hold_wall, hold_steps_per_s=hold_sps, hold_rtf=hold_sps*self.dt,
                       hold_mean_normal_N=np.mean(self.hold_forces, axis=0).tolist())
        if self.mode == "slip":
            before = s["before_drop"]
            last = self.last_contact or (before["time_s"], before["marker_in_jaws_mm"])
            slip = hold["marker_in_jaws_mm"] - before["marker_in_jaws_mm"]
            contact_slide = last[1]-before["marker_in_jaws_mm"]
            metrics.update(slip_mm=slip, sliding_to_last_contact_mm=contact_slide,
                           last_contact_after_drop_s=last[0]-before["time_s"],
                           contact_free_before_release_s=hold["time_s"]-last[0],
                           observed_wet_mu=self.mu_after_drop)
            tests.update(was_holding=min(before["normal_N"]) > 3 and before["traction_N"] > .8,
                         friction_drop=self.mu_after_drop == self.wet_mu and .12 <= self.wet_mu <= .2,
                         closed=hold["target_rad"] == before["target_rad"]
                         and max(map(abs, hold["jaw_rad"])) < .06,
                         slid=slip > 4 and contact_slide > 1, detached=sum(hold["contacts"]) == 0
                         and hold["time_s"] - last[0] > .05, recovered=abs(extension) < .5,
                         no_yield=self.max_plastic < 1e-4)
        else:
            fraction = residual/extension if extension > 0 else 0.
            creep = hold["marker_in_jaws_mm"]-pinch["marker_in_jaws_mm"]
            metrics.update(stretch_mm=extension, permanent_set_fraction=fraction,
                           recovered_mm=extension-residual, marker_drift_mm=creep,
                           max_abs_marker_drift_mm=self.max_drift)
            tests.update(held=all(3 <= f <= 8 for f in hold["normal_N"]) and self.max_drift < .5,
                         retracted=abs(extension-hold["retraction_mm"]) < .6)
            if self.mode == "elastic":
                tests.update(elastic=10 <= extension <= 15 and 10 <= extension-residual <= 15,
                             traction=min(self.hold_traction) >= .8 and max(self.hold_traction) <= 3.5,
                             naive_violation=pinch["clearance_mm"] > 0 and self.min_clearance <= 0,
                             springback=abs(fraction) < .2, no_yield=self.max_plastic < 1e-4)
            else:
                tests.update(yielded=hold["plastic_max_raw_m2"] > 0 and relax["plastic_max_raw_m2"] > 0
                             and hold["plastic_max"] > .001 and relax["plastic_max"] > .001,
                             permanent_set=.2 < residual < extension and extension > 15)
        metrics.update(passed=all(tests.values()), checks={k: bool(v) for k, v in tests.items()},
                       samples=s)
        if self.detailed:
            metrics["trace"] = self.trace
        return metrics
