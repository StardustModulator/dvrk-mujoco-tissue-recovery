"""Sensorless fusion for the anchored flap task."""
from __future__ import annotations

from math import dist, hypot

from ..contracts import CRTKObservation, EstimatorOutput, RegimeEstimate
from .estimator import _visibility
from .observer import GeneralizedMomentumObserver


class StripEstimator:
    """Use optical extension as a load proxy with a broad material prior.

    Weight the motor and visual estimates by inverse squared half-width.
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
        closed = obs.jaw_pos < .18 and obs.jaw_vel < .25
        pinched = closed and obs.jaw_pos > .08 and obs.jaw_effort < -.003
        if not closed:
            self.offset = None
            self.lost = False
        if self.contact and closed and obs.jaw_pos < .08:
            self.lost = True

        if visible:
            self.stretch = max(0., edge.stretch_m)
        elif self.last_z is not None and self.contact:
            self.stretch = max(0., self.stretch + self.last_z - tip[2])
        self.last_z = tip[2]
        self.contact = pinched or (self.contact and closed and obs.jaw_pos > .08)
        slip = float(self.lost)
        if visible and self.contact:
            offset = edge.edge_pos_m - tip
            if self.offset is None:
                self.offset = offset
            travel = dist(offset, self.offset)
            flow = dist(edge.edge_vel_mps, obs.ee_vel[:3])
            # At 100 Hz, 0.1 m/s is a full millimetre between samples.
            slip = max(slip, min(1., max(travel / .002, flow / .2)))
        if not self.contact:
            self.offset = None
            self.stretch = 0.

        x = self.stretch if self.contact else 0.
        strain = x / .036
        # A central bite loads part of the 22 mm width. Gate 0 gives an
        # effective small-strain stiffness of ~136 N/m (full EA/L = 191).
        prior = 136. * x * (1 + 1.5 * strain + .5 * strain**2)
        width = .06 + .20 * prior + .20 * (1 - visible)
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
            limit = .59
            yielding = min(1., max(0., (local - limit + .02) / .02))
            regime = RegimeEstimate.YIELD_ONSET if yielding >= .95 else RegimeEstimate.ELASTIC

        return EstimatorOutput(obs.timestamp, float(force), float(uncertainty), float(strain),
                               float(slip), float(yielding), regime, self.contact)
