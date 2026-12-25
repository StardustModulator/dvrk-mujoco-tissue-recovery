"""Deterministic, episode-local plant and endoscope faults."""
from __future__ import annotations

from dataclasses import replace
from math import cos, isfinite, pi, sin

import numpy as np

from ..contracts import FaultSpec, VisualEdgeObservation
from .kinematics import MOUNT


class FaultInjector:
    """Capture the nominal material once so resets never compound a shift."""

    def __init__(self, model, spec: FaultSpec = FaultSpec()):
        self._model = model
        self._pads = [model.geom(f"arm/pad_{i}").id for i in (1, 2)]
        self._mu = model.flex_friction[0, 0]
        self._pad_mu = model.geom_friction[self._pads, 0].copy()
        self._stretch = model.flex_stiffness.copy()
        self._bend = model.flex_bending.copy()
        self._yield = model.flex_yield.copy()
        self.reset(spec)

    def reset(self, spec: FaultSpec) -> None:
        if spec.trocar_drift and not (.005 <= spec.trocar_drift_amp_m <= .015
                                      and .2 <= spec.trocar_drift_freq_hz <= .3):
            raise ValueError("Expected 5–15 mm drift at 0.2–0.3 Hz")
        if spec.wet_slip and not 0 <= spec.wet_slip_mu <= self._mu:
            raise ValueError("Wet friction must be between zero and dry friction")
        young = spec.young_scale if spec.stiffness_yield_shift else 1.
        yield_scale = spec.yield_scale if spec.stiffness_yield_shift else 1.
        if not all(isfinite(x) and x > 0 for x in (young, yield_scale)):
            raise ValueError("Material scales must be positive and finite")

        self.spec = spec
        self._visible = None
        self._wet = False
        m = self._model
        m.flex_friction[0, 0] = self._mu
        m.geom_friction[self._pads, 0] = self._pad_mu
        # Both compiled elastic tensors are linear in Young's modulus.
        m.flex_stiffness[:] = self._stretch * young
        m.flex_bending[:] = self._bend * young
        m.flex_yield[:] = self._yield * yield_scale

    def drift_m(self, time_s: float) -> float:
        s = self.spec
        if not s.trocar_drift:
            return 0.
        return s.trocar_drift_amp_m * sin(2 * pi * s.trocar_drift_freq_hz * time_s)

    def apply(self, data) -> None:
        """Move only the RCM mount. The sheet, camera and fixture stay fixed."""
        s = self.spec
        if s.wet_slip and not self._wet and data.time + 1e-12 >= s.wet_slip_time_s:
            self._model.flex_friction[0, 0] = s.wet_slip_mu
            self._model.geom_friction[self._pads, 0] = s.wet_slip_mu
            self._wet = True
        # Pose-only motion would omit mount speed from the contact Jacobian.
        omega = 2 * pi * s.trocar_drift_freq_hz
        data.qpos[MOUNT] = self.drift_m(data.time)
        data.qvel[MOUNT] = (s.trocar_drift_amp_m * omega * cos(omega * data.time)
                            if s.trocar_drift else 0.)

    def visual(self, edge: VisualEdgeObservation) -> VisualEdgeObservation:
        s = self.spec
        elapsed = edge.timestamp + 1e-12 - s.occlusion_start_s
        if s.visual_occlusion and 0 <= elapsed < s.occlusion_duration_s:
            # Hold the last visible measurement. Do not transmit hidden motion.
            pos = self._visible.edge_pos_m if self._visible else np.zeros(3)
            stretch = self._visible.stretch_m if self._visible else 0.
            return replace(edge, edge_pos_m=pos.copy(), edge_vel_mps=np.zeros(3),
                           stretch_m=stretch, local_strain=None, occluded=True, confidence=0.)
        self._visible = replace(edge, edge_pos_m=edge.edge_pos_m.copy())
        return edge
