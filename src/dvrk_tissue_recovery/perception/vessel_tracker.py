"""Online registration of the vessel from endoscope pixels and camera calibration.

The pre-operative plan gives the shape and the nominal pose of the vascular
tree, the same prior that the fixed no-go fixture uses. This module estimates
the 3D translation of the tree from that pose. It never receives a simulator
model, a fault or a true pose.

A straight tube fixes only the one direction across its image. The kink and the
side branches run in other directions, so together they also fix the depth.
"""
from __future__ import annotations

from dataclasses import replace
from math import exp, sqrt
from typing import NamedTuple

import numpy as np

from ..contracts import VesselObservation


class Tube(NamedTuple):
    """One straight piece of the tree, in world metres at the nominal pose."""

    start: tuple[float, float, float]
    end: tuple[float, float, float]
    radius_m: float


# The trunk, the kinked continuation and three side branches. Pieces that the
# bed hides at the nominal pose are left out.
PREOPERATIVE_TREE = (
    Tube((-.0036, -.026, .1124), (-.0036, .026, .1124), .00165),
    Tube((-.0036, -.026, .1124), (-.009, -.044, .118), .00165),
    Tube((-.0036, .016, .1124), (-.006, .035, .135), .001),
    Tube((-.0036, -.015, .1124), (-.014, -.045, .094), .0012),
)
TREE_CENTER_M = (-.0036, 0., .1124)

# Lens and segmentation. The vessel is teal, so it is dark in red alone.
VESSEL_RED = 33.
MIN_CONTRAST = 70.
SEARCH_PX = 6.
STEP_PX = .5
# Error model, checked on development seeds only. Neighbouring samples share
# pixels, and a static scene repeats its aliasing in every frame. The second
# term is therefore a floor that no amount of averaging removes.
SAMPLE_STD_PX = .22
SYSTEMATIC_STD_M = .00015
# Credible registration error before any image, per axis.
PRIOR_STD_M = .002
# Stands in for "this frame says nothing" along a direction it does not observe.
UNOBSERVED_STD_M = .05
# How far the vessel may wander per second while nobody sees it.
DRIFT_MPS = .0005
# Standard deviation admitted when confidence is zero.
LOST_STD_M = .0005
CONFIDENCE_TIME_S = .10
MIN_SAMPLES = 25
# Enough to start moving towards a tree that is not where it was expected.
MIN_START_SAMPLES = 8
# Other starting shifts for the first registration, or after losing the tree.
# Mostly along the image columns, where the profiles only reach a few pixels.
RESTARTS_M = ((0., 0., -.0012), (0., 0., .0012), (0., .0012, -.0008), (0., -.0012, -.0008),
              (0., .0012, .0008), (0., -.0012, .0008))
FULL_SAMPLES = 50
# Normalized innovation that starts to look like a different registration, and the
# share of it admitted to the covariance on every such frame.
GATE = 3.
REOPEN = .03


class _Frame(NamedTuple):
    """What one image alone says. The nominal pose is not in it, see `_fit`."""

    shift: np.ndarray
    covariance: np.ndarray
    quality: float


class RGBVesselTracker:
    """Register the known tree to each frame and filter the result over time."""

    def __init__(self, camera_pos_m: np.ndarray, camera_axes: np.ndarray, fovy_deg: float,
                 tree: tuple[Tube, ...] = PREOPERATIVE_TREE,
                 center_m: tuple[float, float, float] = TREE_CENTER_M) -> None:
        self._origin = np.array(camera_pos_m, dtype=float)
        self._axes = np.array(camera_axes, dtype=float).reshape(3, 3)
        self._tan_half_fovy = np.tan(np.deg2rad(fovy_deg) / 2)
        self._center = np.array(center_m, dtype=float)
        points, tangents, radii = [], [], []
        for tube in tree:
            a, b = np.array(tube.start), np.array(tube.end)
            length = float(np.linalg.norm(b - a))
            s = np.arange(.0003, length, .0006)
            points.append(a + s[:, None] * (b - a) / length)
            tangents.append(np.tile((b - a) / length, (len(s), 1)))
            radii.append(np.full(len(s), tube.radius_m))
        self._points, self._tangents = np.concatenate(points), np.concatenate(tangents)
        self._radii = np.concatenate(radii)
        self._clear = self._away_from_junctions(tree)
        self.reset()

    def _away_from_junctions(self, tree) -> np.ndarray:
        """Drop samples whose profile would also cross another piece."""
        clear = np.ones(len(self._points), dtype=bool)
        for tube in tree:
            a, d = np.array(tube.start), np.subtract(tube.end, tube.start)
            t = np.clip((self._points - a) @ d / (d @ d), 0., 1.)
            distance = np.linalg.norm(self._points - a - t[:, None] * d, axis=1)
            own = distance < 1e-9
            clear &= own | (distance > self._radii + tube.radius_m + .0012)
            # Its own ends are round, so the width there is not the tube's.
            end = np.minimum(t, 1 - t) * np.linalg.norm(d)
            clear &= ~own | (end > .0012)
        return clear

    def reset(self) -> None:
        self._shift = np.zeros(3)
        self._covariance = np.eye(3) * PRIOR_STD_M**2
        self._time: float | None = None
        self._seen_at: float | None = None
        self.confidence = 0.
        self._last: VesselObservation | None = None

    def _project(self, points: np.ndarray, focal: float, size: tuple[int, int]):
        """Pixel coordinates (column, row), depths and local coordinates."""
        local = (points - self._origin) @ self._axes
        depth = -local[:, 2]
        h, w = size
        uv = np.column_stack((w / 2 + focal * local[:, 0] / depth,
                              h / 2 - focal * local[:, 1] / depth))
        return uv, depth, local

    @staticmethod
    def _sample(image: np.ndarray, uv: np.ndarray) -> np.ndarray:
        """Bilinear values at continuous pixel coordinates, NaN outside."""
        h, w = image.shape
        x, y = uv[..., 0] - .5, uv[..., 1] - .5
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        inside = (x0 >= 0) & (y0 >= 0) & (x0 < w - 1) & (y0 < h - 1)
        x0, y0 = np.clip(x0, 0, w - 2), np.clip(y0, 0, h - 2)
        fx, fy = x - x0, y - y0
        value = ((1 - fy) * ((1 - fx) * image[y0, x0] + fx * image[y0, x0 + 1])
                 + fy * ((1 - fx) * image[y0 + 1, x0] + fx * image[y0 + 1, x0 + 1]))
        return np.where(inside, value, np.nan)

    def _measure(self, red: np.ndarray, teal: np.ndarray, shift: np.ndarray, focal: float):
        """Offsets in pixels from the predicted centreline, with their Jacobian."""
        points, tangents = self._points[self._clear], self._tangents[self._clear]
        uv, depth, local = self._project(points + shift, focal, red.shape)
        ahead, *_ = self._project(points + shift + 1e-4 * tangents, focal, red.shape)
        along = ahead - uv
        along /= np.linalg.norm(along, axis=1)[:, None]
        normal = np.column_stack((-along[:, 1], along[:, 0]))
        offsets = np.arange(-SEARCH_PX, SEARCH_PX + STEP_PX / 2, STEP_PX)
        grid = uv[:, None] + offsets[None, :, None] * normal[:, None]
        profile, chroma = self._sample(red, grid), self._sample(teal, grid)
        # Background on each side separately, as the trunk separates two tissues.
        dark = (profile < .5 * np.nanmax(profile, axis=1, initial=1., keepdims=True)) & (chroma > .5)
        count = dark.sum(axis=1)
        middle = (dark * offsets).sum(axis=1) / np.maximum(count, 1)
        width = 2 * focal * self._radii[self._clear] / depth
        valid = np.isfinite(profile).all(axis=1) & (count > 0)
        side = offsets[None] - middle[:, None]
        reach = width[:, None] / 2 + 1.
        left, right = (side < -reach) & (side > -reach - 2.), (side > reach) & (side < reach + 2.)
        valid &= left.any(axis=1) & right.any(axis=1)
        value = np.where(np.isfinite(profile), profile, 0.)
        level = [np.sum(value * m, axis=1) / np.maximum(m.sum(axis=1), 1) for m in (left, right)]
        background = np.where(side < 0, level[0][:, None], level[1][:, None])
        contrast = np.minimum(*level) - VESSEL_RED
        cover = np.clip((background - value) / np.maximum(background - VESSEL_RED, 1.), 0., 1.)
        cover *= np.abs(side) < reach
        area = cover.sum(axis=1) * STEP_PX
        center = (cover * offsets).sum(axis=1) * STEP_PX / np.maximum(area, 1e-9)
        # A tool, the flap, a glint or the bed over one side changes the width, and
        # would also pull the centre. Half-buried pieces must not pass.
        valid &= (contrast > MIN_CONTRAST) & (np.abs(area - width) < .10 * width + .15)
        # Pinhole derivative of the column and row in camera axes.
        zero = np.zeros(len(depth))
        du = np.column_stack((focal / depth, zero, focal * local[:, 0] / depth**2))
        dv = np.column_stack((zero, -focal / depth, -focal * local[:, 1] / depth**2))
        jacobian = (normal[:, :1] * du + normal[:, 1:] * dv) @ self._axes.T
        return center[valid], jacobian[valid]

    def _register(self, rgb: np.ndarray) -> _Frame | None:
        """Robust least-squares translation of the whole tree for one frame."""
        r, g, b = rgb.astype(float).transpose(2, 0, 1)
        teal = ((g > 1.6 * r) & (b > 1.6 * r) & (g > 40.)).astype(float)
        if teal.sum() < MIN_SAMPLES:
            return None
        focal = rgb.shape[0] / (2 * self._tan_half_fovy)
        found = self._fit(r, teal, focal, self._shift)
        if found is None or (self._seen_at is None and found.quality < .8):
            # A tree far from the start matches too few profiles, or only some
            # of its pieces. Keep the start that explains the most.
            others = (self._fit(r, teal, focal, self._shift + start) for start in RESTARTS_M)
            found = max((f for f in (found, *others) if f is not None),
                        key=lambda f: f.quality, default=None)
        return found

    def _fit(self, r: np.ndarray, teal: np.ndarray, focal: float, start: np.ndarray
             ) -> _Frame | None:
        prior = np.eye(3) / PRIOR_STD_M**2
        shift = start.copy()
        for _ in range(8):
            offset, jacobian = self._measure(r, teal, shift, focal)
            if len(offset) < MIN_START_SAMPLES:
                return None
            # The start cancels, so this is a fit to absolute position.
            target = offset + jacobian @ shift
            estimate = shift
            for _ in range(5):
                error = target - jacobian @ estimate
                scale = max(.10, 1.5 * float(np.median(np.abs(error))))
                weight = 1. / (1. + (error / (2 * scale))**2)**2
                information = (jacobian.T * weight) @ jacobian / SAMPLE_STD_PX**2 + prior
                estimate = np.linalg.solve(
                    information, (jacobian.T * weight) @ target / SAMPLE_STD_PX**2)
            step, shift = estimate - shift, estimate
            if np.abs(step).max() < 1e-6:
                break
        if len(offset) < MIN_SAMPLES:
            return None
        rms = sqrt(float(np.sum(weight * error**2) / np.sum(weight)))
        quality = min(1., weight.sum() / FULL_SAMPLES) * exp(-(rms / .6)**2)
        # The prior only steadied the iterations. The filter starts from it, so it
        # must not come back with every frame: two visible pieces leave a direction
        # open, and repeating the plan there would pass for evidence.
        information += np.eye(3) / UNOBSERVED_STD_M**2 - prior
        covariance = np.linalg.inv(information)
        shift = covariance @ ((jacobian.T * weight) @ target) / SAMPLE_STD_PX**2
        return _Frame(shift, covariance * max(1., (rms / SAMPLE_STD_PX)**2), quality)

    def update(self, rgb: np.ndarray, timestamp: float) -> VesselObservation:
        dt = 0. if self._time is None else timestamp - self._time
        if dt < 0 or (dt == 0. and self._time is not None):
            raise ValueError("Expected increasing exposure times")
        self._time = timestamp
        frame = self._register(rgb)
        quality = 0.
        if frame is not None:
            # All the wander since the last registration, so that a vessel that moved
            # while hidden is plausible, and a doubted frame does not hide it.
            unseen = 0. if self._seen_at is None else timestamp - self._seen_at
            self._covariance = self._covariance + np.eye(3) * (DRIFT_MPS * unseen)**2
            innovation = frame.shift - self._shift
            surprise = 0.
            if self._seen_at is not None:
                spread = self._covariance + frame.covariance + np.eye(3) * SYSTEMATIC_STD_M**2
                surprise = float(innovation @ np.linalg.solve(spread, innovation)) / 3
            quality = frame.quality * exp(-max(0., surprise - GATE) / 6.)
            noise = frame.covariance / max(quality, .05)**2
            gain = self._covariance @ np.linalg.inv(self._covariance + noise)
            self._shift = self._shift + gain @ innovation
            self._covariance = (np.eye(3) - gain) @ self._covariance
            self._covariance = (self._covariance + self._covariance.T) / 2
            if surprise > GATE:
                # Widen after the update, so one odd frame moves little. After a few
                # of them the change is credible and is then followed.
                self._covariance = self._covariance + REOPEN * np.outer(innovation, innovation)
        # Confidence follows the first frame at once and is smooth afterwards.
        blend = 1. if self._seen_at is None else 1. - exp(-dt / CONFIDENCE_TIME_S)
        self.confidence = float(self.confidence + blend * (quality - self.confidence))
        if frame is not None:
            self._seen_at = timestamp
        self._last = self._observation(timestamp)
        return self._last

    def _observation(self, timestamp: float) -> VesselObservation:
        """Transverse uncertainty is the worst direction normal to the trunk."""
        unseen = 0. if self._seen_at is None else timestamp - self._seen_at
        across = self._covariance[np.ix_([0, 2], [0, 2])]
        variance = float(np.linalg.eigvalsh(across)[-1]) + SYSTEMATIC_STD_M**2
        variance += (LOST_STD_M * (1. - self.confidence))**2 + (DRIFT_MPS * unseen)**2
        return VesselObservation(
            timestamp, self._center + self._shift, sqrt(variance), self.confidence,
            capture_timestamp_s=self._time)

    def sample(self, timestamp: float) -> VesselObservation:
        """Hold the last registration between exposures."""
        if self._last is None:
            raise RuntimeError("No endoscopic frame yet")
        return replace(self._last, timestamp=timestamp)
