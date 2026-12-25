"""Sensorless classification of a grasped strip during axial retraction."""

from __future__ import annotations

from collections import deque
from math import dist, sqrt

from ..contracts import CRTKObservation, EstimatorOutput, RegimeEstimate
from .observer import GeneralizedMomentumObserver


def _visibility(obs: CRTKObservation) -> float:
    edge = obs.visual_edge
    if not edge.occluded and edge.confidence >= 0.4:
        return min(1.0, edge.confidence)
    return 0.0


class _LoadingCurve:
    """Compare local tangent stiffness with a fit to the elastic loading ramp."""

    _MIN_STIFFNESS_N_PER_M = 1.0

    def __init__(self, yield_extension_m: float) -> None:
        # Scale the nominal fitting spans down for a shorter pre-yield ramp.
        self._scale = min(1.0, yield_extension_m / 0.009)
        self._samples: deque[tuple[float, float]] = deque()
        self.reset()

    def reset(self) -> None:
        self._samples.clear()
        self._start = 0.0
        self._window = 0.005 * self._scale
        self._reference = self._softening = 0.0

    def update(self, stretch: float, force: float) -> float:
        # Work in displacement bins so a dwell cannot look like softening.
        # Unloading starts a new curve. Allow small edge-tracking jitter.
        samples = self._samples
        if samples and stretch < samples[-1][0] - 0.0002:
            self.reset()
        if not samples:
            self._start = stretch
        elif stretch < samples[-1][0] + 0.00005:
            return self._softening
        samples.append((stretch, force))

        # Skip the first 2 mm of motion when fitting the 5 mm reference
        # ramp. Breakaway effort can otherwise look like high stiffness.
        while len(samples) > 2 and stretch - samples[1][0] >= self._window:
            samples.popleft()
        if stretch - self._start < 0.007 * self._scale:
            return 0.0
        mean_x = sum(x for x, _ in samples) / len(samples)
        tangent = sum((x - mean_x) * f for x, f in samples) / sum(
            (x - mean_x) ** 2 for x, _ in samples
        )
        if not self._reference:
            if tangent < self._MIN_STIFFNESS_N_PER_M:
                return 0.0
            self._reference = tangent
            # Choose a shorter window for clean signals. Aim for a force
            # rise of 20 residual standard deviations on the elastic ramp.
            intercept = sum(f - tangent * x for x, f in samples) / len(samples)
            rms = sqrt(sum((f - tangent * x - intercept) ** 2 for x, f in samples) / len(samples))
            self._window = min(0.006 * self._scale, max(0.0015 * self._scale, 20 * rms / tangent))
            return 0.0
        self._softening = max(0.0, min(1.0, 1.0 - tangent / self._reference))
        return self._softening


class _GraspTracker:
    """Fuse a supplied traction measurement with jaw and visual observations."""

    def __init__(self, rest_length_m: float, yield_strain: float) -> None:
        if rest_length_m <= 0 or yield_strain <= 0:
            raise ValueError("Expected positive rest length and yield strain")
        self.rest_length_m = rest_length_m
        self.yield_strain = yield_strain
        self._curve = _LoadingCurve(rest_length_m * yield_strain)
        self.reset()

    def reset(self) -> None:
        self._jaw: float | None = None
        self._insertion = 0.0
        self._stretch = 0.0
        self._edge_offset = None
        self._curve.reset()
        self._recent: deque[tuple[float, float, float]] = deque()

    def _drop_score(self, time: float, stretch: float, force: float, width: float) -> float:
        # Track the peak over 60 ms, long enough to include the observer lag.
        # A commanded unloading stroke can also decrease force.
        while self._recent and time - self._recent[0][0] > 0.060:
            self._recent.popleft()
        while self._recent and self._recent[-1][2] <= force:
            self._recent.pop()
        self._recent.append((time, stretch, force))
        _, peak_x, peak = self._recent[0]
        if stretch < peak_x - 0.0002:
            return 0.0
        threshold = max(0.05, 0.25 * peak, 0.35 * width)
        return min(1.0, (peak - force) / (2 * threshold))

    def update(
        self, obs: CRTKObservation, force: float, width: float, visibility: float
    ) -> EstimatorOutput:
        edge = obs.visual_edge
        insertion = float(obs.joint_pos[2])
        if visibility:
            stretch = max(0.0, edge.stretch_m)
        elif self._jaw is not None:
            # Positive retraction decreases insertion on the inverted bench.
            stretch = max(0.0, self._stretch + self._insertion - insertion)
        else:
            stretch = 0.0

        # The 0.74 mm strip between two ~7 mm jaws holds each blade near
        # 0.05 rad. A rapid closure through the pinch is evidence of escape.
        snap = self._jaw is not None and (
            self._jaw - obs.jaw_pos > 0.025
            or (obs.jaw_pos < 0.03 and (obs.jaw_vel < -0.5 or self._jaw - obs.jaw_pos > 0.01))
        )
        closed = obs.jaw_pos < 0.12
        contact = closed and (abs(obs.jaw_effort) > 0.00005 or stretch > 0.00015)
        if not contact:
            self.reset()
            regime = RegimeEstimate.SLIP if snap else RegimeEstimate.NO_CONTACT
            if closed and not visibility:
                regime = RegimeEstimate.OCCLUDED
            return EstimatorOutput(obs.timestamp, force, width, 0.0, float(snap), 0.0, regime, False)

        self._jaw = obs.jaw_pos
        self._stretch = stretch
        self._insertion = insertion
        strain = stretch / self.rest_length_m
        slip = max(float(snap), self._drop_score(obs.timestamp, stretch, force, width))
        yielding = 0.0
        if not visibility:
            # Never bridge a missing interval in a force/stretch derivative.
            self._edge_offset = None
            self._curve.reset()
            regime = RegimeEstimate.OCCLUDED
        else:
            offset = obs.ee_pose[:3, :3].T @ (edge.edge_pos_m - obs.ee_pose[:3, 3])
            if self._edge_offset is None:
                self._edge_offset = offset
            travel = dist(offset, self._edge_offset)
            relative_speed = dist(edge.edge_vel_mps, obs.ee_vel[:3])
            # Instantaneous flow catches a fast escape. Relative travel also
            # catches slow sliding through a bite with a fixed initial offset.
            relative_motion = max(relative_speed / 0.01, travel / 0.001)
            slip = max(slip, min(1.0, 0.5 * visibility * relative_motion))
            if slip >= 0.5:
                regime = RegimeEstimate.SLIP
                self._curve.reset()
            else:
                softening = self._curve.update(stretch, force)
                if strain >= self.yield_strain:
                    yielding = softening * visibility
                # A fresh pinch or static hold has no resolved loading slope.
                # Retain the intact-grasp classification until evidence arrives.
                regime = RegimeEstimate.YIELD_ONSET if yielding >= 0.7 else RegimeEstimate.ELASTIC
        return EstimatorOutput(obs.timestamp, force, width, strain, slip, yielding, regime, True)


class SensorlessMultimodalEstimator:
    """Estimate axial load and grasp regime from time-ordered CRTK samples."""

    def __init__(
        self,
        *,
        rest_length_m: float = 0.036,
        yield_strain: float = 0.25,
        observer: GeneralizedMomentumObserver | None = None,
    ) -> None:
        self.observer = observer if observer is not None else GeneralizedMomentumObserver()
        self._tracker = _GraspTracker(rest_length_m, yield_strain)

    def reset(self) -> None:
        self.observer.reset()
        self._tracker.reset()

    def update(self, obs: CRTKObservation) -> EstimatorOutput:
        force, width = self.observer.update(obs)
        visibility = _visibility(obs)
        return self._tracker.update(obs, force, width + 0.75 * (1 - visibility), visibility)

    __call__ = update
