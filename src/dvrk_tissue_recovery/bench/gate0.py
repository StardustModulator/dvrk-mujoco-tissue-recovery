"""Gate 0 vessel steering check and synchronized contact replay."""
from __future__ import annotations

from pathlib import Path

import mujoco as mj
import numpy as np

from .. import frames
from ..contracts import RegimeEstimate, SafetyTier
from ..sim.arm import require
from ..sim.scene import CLOSE, DX, LENGTH, NX, NY, OPEN, THICKNESS, Specimen
from ..sim.trial import ELASTIC_STROKE, MODES, Trial
from .demo import Telemetry, render_split_screen_video, tissue_perimeter


def check_steering(render=False, *, root=Path(".")):
    """Compare matched straight and CBF-filtered 13.2 mm commands at 100 Hz."""
    from ..control.strip import StripController
    from ..perception.strip import StripEstimator
    from ..sim import DVRKTissueEnv

    env = DVRKTissueEnv()
    controller, estimator = StripController(recovery=False), StripEstimator()
    results = {}
    try:
        for method in ("straight", "cbf"):
            obs = env.reset(seed=0)
            max_offset = 0.
            trace = []
            solves = []
            # Ramp closure, dwell, pull at 16.5 mm/s for 800 ms, then hold.
            for i in range(130):
                angle = OPEN + (CLOSE - OPEN)*min(1., (i+1)/15)
                vz = -ELASTIC_STROKE/.8 if 25 <= i < 105 else 0.
                velocity = np.array([0., 0., vz])
                if method == "cbf":
                    cmd = controller(obs, estimator.update(obs), np.r_[velocity, angle])
                    solves.extend(cmd.qp_samples or [(cmd.qp_status, cmd.solve_time_ms)])
                    require(cmd.qp_status == "optimal", "Steering QP failed")
                    velocity, angle = cmd.ee_vel_cmd, cmd.jaw_pos_cmd
                obs = env.step_cartesian_velocity(velocity, angle)
                max_offset = max(max_offset, abs(obs.ee_pose[0, 3]))
                trace.append(1000*env.evaluator.clearance_m)
            e = env.evaluator
            require(e.stretch_m >= .010 and e.grasped and .8 <= e.traction_N <= 3.5
                    and not e.slip_occurred and not e.plastic_yield_violated,
                    f"{method} pull failed {e.metrics()}")
            results[method] = dict(min_clearance_mm=1000*e.min_clearance_m, max_offset_mm=1000*max_offset,
                                   stretch_mm=1000*e.stretch_m, traction_N=e.traction_N,
                                   qp_solves=len(solves), qp_failures=sum(s != "optimal" for s, _ in solves),
                                   clearance_mm_100hz=trace)
        require(results["straight"]["min_clearance_mm"] <= 0 < results["cbf"]["min_clearance_mm"],
                "Expected only the straight pull to enter the vessel")
        if render:
            results["frame"] = frames.steering(env, results, root)
        return results
    finally:
        env.close()


def physics_summary():
    """Rerun Gate 0 v2 nominal contact trials on both meshes and fast steering."""
    meshes = {}
    for mesh in ("fast", "hires"):
        trials = meshes[mesh] = {}
        for mode in MODES:
            trial = Trial(Specimen(), mode, tissue_mode=mesh)
            result = trial.run()
            require(result["passed"], f"Gate 0 {mesh} {mode} failed {result['checks']}")
            trials[mode] = dict(
                peak_traction_N=result["peak_traction_N"], hold_traction_N=result["hold_traction_N"],
                jaw_pinch_N=result["samples"]["pinch"]["normal_N"],
                plastic_strain_max=result["plastic_max"], steps=result["steps"],
                nan_or_inf=result["nan_or_inf"], warnings=result["warnings"],
                neq_grasp=result["equalities"]["neq_grasp"], welds=result["equalities"]["welds"])
    steering = check_steering()
    rows = [row for mesh in meshes.values() for row in mesh.values()]
    return dict(
        gate_version=2, nominal=meshes,
        min_vessel_clearance_mm={k: v["min_clearance_mm"] for k, v in steering.items()},
        neq_grasp=max(r["neq_grasp"] for r in rows), welds=max(r["welds"] for r in rows),
        nan_count=sum(r["nan_or_inf"] for r in rows) +
                  sum(int(np.isnan(v["clearance_mm_100hz"]).sum()) for v in steering.values()),
        warning_count=sum(r["warnings"] for r in rows),
        qp_solves=sum(v["qp_solves"] for v in steering.values()),
        qp_failures=sum(v["qp_failures"] for v in steering.values()))


class _Replay(Trial):
    def __init__(self, mode):
        super().__init__(Specimen(), mode, detailed=True)
        self.telemetry = []
        self.ftp = self.last_force = 0.
        self.tier = SafetyTier.NOMINAL

    def observe(self, phase):
        super().observe(phase)
        force = self.traction
        self.ftp += (force + self.last_force) * self.dt / 2
        self.last_force = force
        if self.d.time + self.dt / 2 < len(self.telemetry) / 60:
            return
        key = f"video_{len(self.telemetry)}"
        self.samples[key] = {"mu": self.m.flex_friction[0, 0]}
        self.frames[key] = np.empty(mj.mj_stateSize(self.m, frames.STATE))
        mj.mj_getState(self.m, self.d, self.frames[key], frames.STATE)

        # Two triangles per cell, three squared rest-length changes per triangle.
        strain = np.abs(np.sqrt(1 + self.d.plastic / self.length2) - 1)
        grid = strain.reshape(NX - 1, NY - 1, 2, 3).max(axis=(2, 3))
        vertices = self.d.flexvert_xpos.reshape(NX, NY, 3)
        outline = tissue_perimeter(vertices)

        # Illustrative optical extension proxy with ideal edge tracking, elastic
        # EA/L, a heuristic band and example limits. Never feeds the trial.
        extension = max(0., self.rest - self.edge_z())
        axial = extension / LENGTH
        area = (NX - 1) * DX * THICKNESS
        estimate = self.specimen.young_Pa * area * axial if min(self.normals) > 0 else 0.
        delta = .06 + .25 * estimate
        hf, hs = 3.5 - estimate - delta, .35 - axial
        if hs <= 0:
            self.tier = SafetyTier.TIER2_RASE_STOP
        elif self.tier != SafetyTier.TIER2_RASE_STOP:
            self.tier = SafetyTier.TIER1_RECOVERY if hf <= 0 else SafetyTier.NOMINAL
        regime = RegimeEstimate.ELASTIC
        if not self.d.ncon:
            regime = RegimeEstimate.NO_CONTACT
        elif self.mode == "slip" and "before_drop" in self.samples:
            regime = RegimeEstimate.SLIP
        elif grid.max() > .001:
            regime = RegimeEstimate.YIELD_ONSET
        self.telemetry.append(Telemetry(
            time_s=self.d.time, plastic_strain=grid, tension_hat_N=estimate,
            tension_uncertainty_N=delta, traction_N=force, h_force=hf, h_strain=hs,
            force_time_product_Ns=self.ftp, regime=regime, safety_tier=self.tier,
            tissue_outline_px=_project(outline, self.d.xpos[self.jaws[0], 2]),
            source="GATE 0   /   ILLUSTRATIVE MONITOR"))


def _project(xyz, hinge):
    """Match the rolled close-up camera in frames.render(detail=True)."""
    az, el = np.deg2rad([121., -4.])
    right = np.array([np.sin(az), -np.cos(az), 0.])
    up = np.array([-np.cos(az) * np.sin(el), -np.sin(az) * np.sin(el), np.cos(el)])
    offsets = (xyz - [0, 0, hinge + .0058]) @ np.stack((right, up)).T
    c, s = np.cos(.36), np.sin(.36)
    return [frames.WIDTH / 2, frames.HEIGHT / 2] + offsets @ [[c, -s], [-s, -c]] * (frames.HEIGHT / .020)


def render_trial(mode, out_mp4):
    trial = _Replay(mode)
    trial.run()
    with mj.Renderer(trial.m, height=frames.HEIGHT, width=frames.WIDTH) as renderer:
        views = (frames.render(renderer, trial, f"video_{i}", detail=True) for i in range(len(trial.telemetry)))
        return render_split_screen_video(views, trial.telemetry, out_mp4)
