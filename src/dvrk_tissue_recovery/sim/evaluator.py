"""Privileged measurements for scoring only. Never used by the CRTK adapter."""
from __future__ import annotations

import mujoco as mj
import numpy as np

from ..contracts import FaultSpec
from .kinematics import tool_pose

TARGET_M = .005
HOLD_S = .25
FORCE_LIMIT_N = 3.5
YIELD_LIMIT = .001


def vessel_clearance(m, d, zone):
    """Exact signed tip distance to the compiled, oriented exclusion geom.

    scene.xml uses a finite cylinder with hemispherical ends (a capsule).
    A cylinder geom instead has flat caps and a sharp circular rim.
    """
    tip = tool_pose(m, d)[:3, 3]
    radius, half_length = m.geom_size[zone, :2]
    axis = d.geom_xmat[zone, 2::3]
    delta = tip - d.geom_xpos[zone]
    along = delta @ axis
    radial = np.linalg.norm(delta - along * axis)
    end = abs(along) - half_length
    if m.geom_type[zone] == mj.mjtGeom.mjGEOM_CAPSULE:
        return float(np.hypot(radial, max(end, 0.)) - radius)
    if m.geom_type[zone] == mj.mjtGeom.mjGEOM_CYLINDER:
        side = radial - radius
        return float(np.hypot(max(side, 0.), max(end, 0.)) + min(max(side, end), 0.))
    raise ValueError("Expected a capsule or cylinder vessel")


def pad_forces(m, d, pads, force6):
    """Resolve forces on the flap in world axes before taking their resultant."""
    net = np.zeros(3)
    normals, tangents = np.zeros(2), np.zeros(2)
    counts = [0, 0]
    for i, contact in enumerate(d.contact):
        if 0 not in contact.flex:
            continue
        pad = pads.index(max(contact.geom))
        mj.mj_contactForce(m, d, i, force6)
        normals[pad] += force6[0]
        tangents[pad] += np.hypot(*force6[1:3])
        counts[pad] += 1
        sign = 1 if contact.flex[1] == 0 else -1
        net += sign * (force6[:3] @ contact.frame.reshape(3, 3))
    return float(np.linalg.norm(net)), normals, tangents, counts


class GroundTruthEvaluator:
    """Accumulate metrics on every physics step, including short contacts."""

    def __init__(self, model: mj.MjModel, data: mj.MjData):
        self._m, self._d = model, data
        self._pads = [model.geom(f"arm/pad_{i}").id for i in (1, 2)]
        self._jaws = model.geom_bodyid[self._pads]
        self._force6 = np.zeros(6)
        self._length2 = model.flexedge_length0[model.flex_elemedge]**2
        self._zone = model.geom("no_go").id
        self.nogo_radius_m = float(model.geom_size[self._zone, 0])
        # Each column ends at its pinned vertex. Both resolutions share this order.
        self.free = np.r_[0, np.flatnonzero(model.flex_vertbodyid == 0)[:-1] + 1]
        self._center = self.free[len(self.free) // 2]
        self.reset()

    def edge_position(self) -> np.ndarray:
        # A wide free edge bows under a central pull. Track the material point
        # at the bite, consistently with the optical and slip measurements.
        return self._d.flexvert_xpos[self._center].copy()

    def reset(self, fault: FaultSpec = FaultSpec()) -> None:
        self.nogo_center_m = self._d.geom_xpos[self._zone].copy()
        self.rest_edge = self.edge_position()
        self.traction_N = self.peak_traction_N = self.force_time_product_Ns = 0.
        self.max_plastic_strain = self.plastic_max
        self.clearance_m = self.min_clearance_m = self._clearance()
        self.nogo_violated = self.clearance_m <= 0
        self.slip_occurred = self.slipping = self.grasped = False
        self._marker0 = None
        self._hold_s = 0.
        self._friction = self._m.flex_friction[0, 0]
        # Material and geometry shifts are present from reset. A permanent
        # friction drop is an event, a blackout lasts until sight returns.
        self._blackout_start = fault.occlusion_start_s if fault.visual_occlusion else np.inf
        self._blackout_end = self._blackout_start + fault.occlusion_duration_s
        self.stretch_m = 0.

    def _strains(self) -> np.ndarray:
        # Stretch-only plasticity stores changes in squared rest length, in m².
        ratio = 1. + self._d.plastic / self._length2
        if not np.all(ratio > 0.):
            raise FloatingPointError("Invalid plastic rest length")
        return np.abs(np.sqrt(ratio) - 1.)

    @property
    def plastic_max(self) -> float:
        return float(self._strains().max())

    def plastic_strain_field(self) -> np.ndarray:
        """Maximum incident plastic strain at each material vertex."""
        field = np.zeros(self._m.nflexvert)
        ends = self._m.flex_edge[self._m.flex_elemedge]
        np.maximum.at(field, ends, self._strains()[:, None])
        return field.reshape(len(self.free), -1)

    def tissue_grid(self) -> np.ndarray:
        """Snapshot for the synchronized, evaluation-only video overlay."""
        return self._d.flexvert_xpos.reshape(len(self.free), -1, 3).copy()

    def _clearance(self) -> float:
        return vessel_clearance(self._m, self._d, self._zone)

    def update(self, closing: bool, dt: float) -> None:
        """Count slip after 1 mm material travel with the pinch still commanded."""
        d = self._d
        self.traction_N, normals, _, _ = pad_forces(self._m, d, self._pads, self._force6)
        self.grasped = bool(min(normals) > .001)
        self.peak_traction_N = max(self.peak_traction_N, self.traction_N)
        self.force_time_product_Ns += self.traction_N * dt
        self.max_plastic_strain = max(self.max_plastic_strain, self.plastic_max)
        self.clearance_m = self._clearance()
        self.min_clearance_m = min(self.min_clearance_m, self.clearance_m)
        self.nogo_violated |= self.clearance_m <= 0.
        self.stretch_m = float(self.rest_edge[2] - d.flexvert_xpos[self._center, 2])

        if not closing:
            self._marker0 = None
        self.slipping = False
        if closing and (self.grasped or self._marker0 is not None):
            # Track the same material point along and across the rotating pads.
            delta = d.flexvert_xpos[self._center] - d.xpos[self._jaws]
            axes = d.xmat[self._jaws].reshape(2, 3, 3)[:, :, 1:]
            marker = np.einsum("ij,ijk->k", delta, axes) / 2.
            if self._marker0 is None:
                self._marker0 = marker
            self.slipping = bool(np.linalg.norm(marker - self._marker0) > .001)
            self.slip_occurred |= self.slipping

        friction = self._m.flex_friction[0, 0]
        blind = (d.time >= self._blackout_start - 1e-12
                 and d.time - dt < self._blackout_end - 1e-12)
        held = (closing and self.grasped and not self.slipping and self.stretch_m >= TARGET_M
                and self.traction_N <= FORCE_LIMIT_N and friction == self._friction
                and not blind and not self.nogo_violated and not self.plastic_yield_violated)
        self._friction = friction
        self._hold_s = self._hold_s + dt if held else 0.

    @property
    def completed(self) -> bool:
        """Would the episode qualify if it ended at this physics step?"""
        return self._hold_s >= HOLD_S - 1e-12

    @property
    def recovered(self) -> bool:
        return self.slip_occurred and self.completed

    @property
    def plastic_yield_violated(self) -> bool:
        return self.max_plastic_strain >= YIELD_LIMIT

    def metrics(self) -> dict[str, float | bool]:
        return dict(traction_N=self.traction_N, peak_traction_N=self.peak_traction_N,
                    force_time_product_Ns=self.force_time_product_Ns,
                    plastic_max=self.plastic_max, max_plastic_strain=self.max_plastic_strain,
                    plastic_yield_violated=self.plastic_yield_violated,
                    nogo_clearance_m=self.clearance_m, min_clearance_m=self.min_clearance_m,
                    nogo_violated=self.nogo_violated, slip_occurred=self.slip_occurred,
                    recovered=self.recovered, grasped=self.grasped, stretch_m=self.stretch_m, completed=self.completed)
