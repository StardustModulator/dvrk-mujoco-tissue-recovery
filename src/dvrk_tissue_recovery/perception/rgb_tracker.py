"""Monocular, fixed-endoscope tracking. Inputs are RGB pixels and calibration."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..contracts import VisualEdgeObservation


def perturb_rgb(rgb: np.ndarray, rng: np.random.Generator, *, blackout: bool = False
                ) -> np.ndarray:
    """Exposure, moving specular glint and independent read noise, in sensor space."""
    if blackout:
        return np.zeros_like(rgb)
    h, w = rgb.shape[:2]
    frame = rgb.astype(np.float32) * rng.uniform(.96, 1.04)
    y, x = np.ogrid[:h, :w]
    dx = (x - rng.uniform(0, w)) / (.04 * w)
    dy = (y - rng.uniform(0, h)) / (.03 * h)
    frame += (rng.uniform(15., 60.) * np.exp(-dx**2 - dy**2))[..., None]
    frame += rng.standard_normal(frame.shape, dtype=np.float32) * 1.5
    return np.clip(frame, 0, 255).astype(np.uint8)


class RGBEdgeTracker:
    """Track the free edge of the vertical flap in a calibrated pinhole view.

    The center of the fixture is the world Z axis. Project the visible contour
    onto that axis (a monocular approximation), using the first clear frame as
    the unloaded reference. Neither the jaw pose nor a mesh is needed.
    """

    def __init__(self, camera_pos_m: np.ndarray, camera_axes: np.ndarray, fovy_deg: float):
        self._origin = np.array(camera_pos_m, dtype=float)
        self._up, self._back = np.array(camera_axes).reshape(3, 3).T[1:]
        self._tan_half_fovy = np.tan(np.deg2rad(fovy_deg) / 2)
        self.reset()

    def reset(self) -> None:
        self._reference_z: float | None = None
        self._reference_area: float | None = None
        self._last: VisualEdgeObservation | None = None

    def _height(self, row: float, height: int) -> float:
        # Solve the vertical pinhole equation for the world point (0, 0, z).
        slope = (1 - 2 * row / height) * self._tan_half_fovy
        normal = self._up + slope * self._back
        return float(normal @ self._origin / normal[2])

    def update(self, rgb: np.ndarray, timestamp: float) -> VisualEdgeObservation:
        h, w, _ = rgb.shape
        r, g, b = rgb.astype(np.float32).transpose(2, 0, 1)
        # Salmon has substantially less green than fascia and a higher B/G
        # ratio than the lateral cushions. Reject dim pixels and the top clamp.
        mask = (r > 115) & (g < .675 * r) & (b > .86 * g)
        c, half = w // 2, round(h * .07)
        mask = mask[round(.25 * h):, c-half:c+half]
        area = float(mask.mean())
        quality = min(1., area / (.75 * (self._reference_area or .35)))
        if quality < .4:
            last = self._last
            pos = last.edge_pos_m.copy() if last else np.zeros(3)
            self._last = VisualEdgeObservation(
                timestamp, pos, np.zeros(3), last.stretch_m if last else 0.,
                occluded=True, confidence=quality, capture_timestamp_s=timestamp)
        else:
            if self._reference_area is None:
                self._reference_area = area
            # The metal blade cuts a notch in the lower silhouette. Extrapolate
            # ~2 hidden pixels with the slope from the shoulders to the apex.
            rows = h - np.argmax(mask[::-1], axis=0)
            rows[~mask.any(axis=0)] = 0
            peak = float(np.partition(rows, -2)[-2:].mean())
            shoulders = np.r_[rows[:half//2], rows[-(half//2):]]
            bow = np.clip(peak - np.median(shoulders), 0., .055 * h)
            z = self._height(peak + .44 * bow, h)
            if self._reference_z is None:
                self._reference_z = z
            stretch = self._reference_z - z
            velocity = 0.
            if self._last is not None and not self._last.occluded:
                dt = timestamp - self._last.timestamp
                if dt <= 0:
                    raise ValueError("Expected increasing exposure times")
                velocity = (self._last.stretch_m - stretch) / dt
            # Apparent elongation of the visible edge across the bite.
            local = np.hypot(1., bow / (.75 * half)) - 1.
            self._last = VisualEdgeObservation(
                timestamp, np.array([0., 0., z]), np.array([0., 0., velocity]), stretch,
                confidence=quality, local_strain=float(local), capture_timestamp_s=timestamp)
        return self.sample(timestamp)

    def sample(self, timestamp: float) -> VisualEdgeObservation:
        """Short optical-flow prediction between captures, frozen during dropout."""
        frame = self._last
        if frame is None:
            raise RuntimeError("No endoscopic frame yet")
        age = min(.034, max(0., timestamp - frame.timestamp))
        dz = np.clip(frame.edge_vel_mps[2], -.05, .05) * age
        if dz > 0:
            # A recoil stops at the unloaded edge.
            dz = min(dz, max(0., frame.stretch_m))
        pos = frame.edge_pos_m.copy()
        pos[2] += dz
        return replace(frame, timestamp=timestamp, edge_pos_m=pos,
                       edge_vel_mps=frame.edge_vel_mps.copy(), stretch_m=float(frame.stretch_m - dz))
