"""Sensorless fusion for the millinewton hanging-strip task."""
from __future__ import annotations

from math import dist, hypot

from ..contracts import CRTKObservation, EstimatorOutput, RegimeEstimate
from .estimator import _visibility
from .observer import GeneralizedMomentumObserver


class StripEstimator:
    """Use optical extension as a load proxy with a broad material prior.

    Motor effort alone cannot resolve the strip. Keep its observer uncertainty
    in newtons and combine the two estimates by inverse squared half-width.
    The visual interval is a heuristic modeling allowance.
    """

    def __init__(self):
        self.observer = GeneralizedMomentumObserver()
        self.reset()

    def reset(self):
        self.observer.reset()
        self.contact = self.lost = False
        self.stretch = 0.
        self.offset = None
        self.last_z = None

    def update(self, obs: CRTKObservation) -> EstimatorOutput:
        motor, motor_width = self.observer.update(obs)
        visible = _visibility(obs)
        edge = obs.visual_edge
        tip = obs.ee_pose[:3, 3]
        # A held pinch resists the closing motor. A rapid closure down to
        # the empty drive angle is evidence of escape, even without flow.
        closed = obs.jaw_pos < .09 and obs.jaw_vel < .25
        pinched = closed and obs.jaw_pos > .043 and obs.jaw_effort < -.0001
        if not closed:
            self.offset = None
            self.lost = False
        if self.contact and closed and obs.jaw_pos < .044:
            self.lost = True

        if visible:
            self.stretch = max(0., edge.stretch_m)
        elif self.last_z is not None and self.contact:
            self.stretch = max(0., self.stretch + self.last_z - tip[2])
        self.last_z = tip[2]
        self.contact = pinched or (self.contact and closed and obs.jaw_pos > .043)
        slip = float(self.lost)
        if visible and self.contact:
            offset = edge.edge_pos_m - tip
            if self.offset is None:
                self.offset = offset
            travel = dist(offset, self.offset)
            flow = dist(edge.edge_vel_mps, obs.ee_vel[:3])
            slip = max(slip, min(1., max(travel / .0016, flow / .024)))
        if not self.contact:
            self.offset = None
            self.stretch = 0.

        x = self.stretch if self.contact else 0.
        strain = x / .036
        # EA/L ~= 1.9 N/m. Finite axial stretch gives a cubic load curve.
        # Cover material variation and edge quantization, widen in the dark.
        nominal = 1.9 * x * (1 + 1.5 * strain + .5 * strain**2)
        prior = 1.25 * nominal
        width = .001 + .45 * nominal + .002 * (1 - visible)
        gain = width**2 / (width**2 + motor_width**2)
        force = prior + gain * (motor - prior)
        uncertainty = hypot((1 - gain) * width, gain * motor_width)

        yielding = 0.
        if not visible:
            regime = RegimeEstimate.OCCLUDED
        elif slip >= .5:
            regime = RegimeEstimate.SLIP
        elif not self.contact:
            regime = RegimeEstimate.NO_CONTACT
        else:
            # A concentrated local stretch near a tracking pinch is an
            # onset warning. Permanent deformation is not observable here.
            local = edge.local_strain or 0.
            limit = .155 if local > strain + .025 else .19
            yielding = min(1., max(0., (local - limit + .02) / .02))
            regime = RegimeEstimate.YIELD_ONSET if yielding >= .95 else RegimeEstimate.ELASTIC

        return EstimatorOutput(obs.timestamp, float(force), float(uncertainty), float(strain),
                               float(slip), float(yielding), regime, self.contact)
