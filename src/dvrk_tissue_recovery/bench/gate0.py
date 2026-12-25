"""Bridge the original Gate 0 trial and renderer to the video API.

This module is used only by the example CLI. The generic video path and
benchmark do not require a simulator or an OpenGL context.
"""
from __future__ import annotations

import mujoco as mj
import numpy as np

from .. import frames
from ..contracts import RegimeEstimate, SafetyTier
from ..sim.scene import DX, LENGTH, NX, NY, THICKNESS, Specimen
from ..sim.trial import Trial
from .demo import Telemetry, render_split_screen_video


class _Replay(Trial):
    def __init__(self, mode):
        super().__init__(Specimen(), mode, detailed=True)
        self.telemetry = []
        self.ftp = self.last_force = 0.
        self.tier = SafetyTier.NOMINAL

    def observe(self, phase):
        super().observe(phase)
        force = float(self.tangents.sum())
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
        outline = np.concatenate((vertices[0], vertices[-1, ::-1]))

        # Illustrative optical extension proxy with ideal edge tracking, elastic
        # EA/L, a heuristic band and example limits. Never feeds the trial.
        extension = max(0., self.rest - self.edge_z())
        axial = extension / LENGTH
        area = (NX - 1) * DX * THICKNESS
        estimate = self.specimen.young_Pa * area * axial if self.d.qpos[6] < .06 else 0.
        delta = .002 + .25 * estimate
        hf, hs = .035 - estimate - delta, .4 - axial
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
    az, el = np.deg2rad([107., -4.])
    right = np.array([np.sin(az), -np.cos(az), 0.])
    up = np.array([-np.cos(az) * np.sin(el), -np.sin(az) * np.sin(el), np.cos(el)])
    offsets = (xyz - [0, 0, hinge + .0058]) @ np.stack((right, up)).T
    c, s = np.cos(.68), np.sin(.68)
    return [frames.WIDTH / 2, frames.HEIGHT / 2] + offsets @ [[c, -s], [-s, -c]] * (frames.HEIGHT / .014)


def render_trial(mode, out_mp4):
    trial = _Replay(mode)
    trial.run()
    with mj.Renderer(trial.m, height=frames.HEIGHT, width=frames.WIDTH) as renderer:
        views = (frames.render(renderer, trial, f"video_{i}", detail=True) for i in range(len(trial.telemetry)))
        return render_split_screen_video(views, trial.telemetry, out_mp4)
