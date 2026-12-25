"""Synchronous CRTK endpoint. Only the simulator clock advances a command."""
from __future__ import annotations

from collections.abc import Callable
from math import radians

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float64]
JointState = tuple[Vector, Vector, Vector, float]
Sample = tuple[Vector, float]
JAW_CLOSE = radians(-20.0)
JAW_OPEN = radians(60.0)


def _scalar(value: float | Vector) -> float:
    a = np.asarray(value, dtype=float)
    if a.shape not in ((), (1,)) or not np.isfinite(a).all():
        raise ValueError("Expected one finite jaw value")
    return float(a.item())


class CRTKJaw:
    """One jaw degree of freedom with either position or motor torque control."""

    def __init__(self, arm: CRTKArm):
        self._arm = arm

    def measured_js(self) -> JointState:
        return self._arm._js(slice(6, 7))

    def measured_jp(self) -> Sample:
        return self._arm._pos[6:].copy(), self._arm._time

    def measured_jf(self) -> Sample:
        return self._arm._effort[6:].copy(), self._arm._time

    def setpoint_js(self) -> JointState:
        return (self._arm._target[6:].copy(), np.zeros(1),
                np.array([self._arm._jaw_torque or 0.]), self._arm._time)

    def servo_jp(self, jp: float | NDArray[np.float64]) -> None:
        self._arm._target[6] = np.clip(_scalar(jp), JAW_CLOSE, JAW_OPEN)
        self._arm._jaw_torque = None

    def move_jp(self, jp: float | NDArray[np.float64]) -> None:
        self.servo_jp(jp)

    def servo_jf(self, jf: float | NDArray[np.float64]) -> None:
        self._arm._jaw_torque = _scalar(jf)

    def close(self) -> None:
        self.move_jp(JAW_CLOSE)

    def open(self) -> None:
        self.move_jp(JAW_OPEN)


class CRTKArm:
    """CRTK in SI units, backed by FK/IK callbacks and one latched motor sample.

    Both move and servo commands are nonblocking. The plant interpolates
    targets and enforces the physical travel and effort limits on each tick.
    """

    def __init__(self, forward: Callable[[Vector], Vector],
                 inverse: Callable[[Vector, Vector], Vector], home: Vector, limits: Vector):
        self._forward = forward
        self._inverse = inverse
        self._home = home.copy()
        self._limits = limits.copy()
        self._target = self._home.copy()
        self._jaw_torque: float | None = None
        self._jaw = CRTKJaw(self)
        self._enabled = False
        self._publish(self._home, np.zeros(7), np.zeros(7), 0., forward(home[:6]),
                      np.eye(4), np.eye(6))

    @property
    def jaw(self) -> CRTKJaw:
        return self._jaw

    def _publish(self, pos: Vector, vel: Vector, effort: Vector, time: float,
                 pose: Vector, base: Vector, jacobian: Vector) -> None:
        self._pos, self._vel, self._effort = pos.copy(), vel.copy(), effort.copy()
        self._time = float(time)
        self._pose = pose.copy()
        self._local = np.linalg.solve(base, pose)
        self._jacobian = jacobian.copy()

    def _js(self, index: slice) -> JointState:
        return (self._pos[index].copy(), self._vel[index].copy(),
                self._effort[index].copy(), self._time)

    def operating_state(self) -> str:
        return "ENABLED" if self._enabled else "DISABLED"

    def enable(self, timeout: float = 0.0) -> bool:
        self._enabled = True
        return True

    def home(self, timeout: float = 0.0) -> bool:
        if not self._enabled:
            return False
        self._target[:] = self._home
        self._jaw_torque = None
        return True

    def measured_js(self) -> JointState:
        return self._js(slice(6))

    def measured_jp(self) -> Sample:
        return self._pos[:6].copy(), self._time

    def measured_jv(self) -> Sample:
        return self._vel[:6].copy(), self._time

    def measured_jf(self) -> Sample:
        return self._effort[:6].copy(), self._time

    def measured_cp(self) -> Sample:
        return self._pose.copy(), self._time

    def local_measured_cp(self) -> Sample:
        return self._local.copy(), self._time

    def measured_cf(self) -> Sample:
        # A motor-side estimate in world coordinates. Limit singular amplification.
        wrench = np.linalg.lstsq(self._jacobian.T, self._effort[:6], rcond=1e-4)[0]
        return wrench, self._time

    def setpoint_js(self) -> JointState:
        return self._target[:6].copy(), np.zeros(6), np.zeros(6), self._time

    def setpoint_cp(self) -> Sample:
        return self._forward(self._target[:6]), self._time

    def servo_jp(self, jp: NDArray[np.float64]) -> None:
        jp = np.asarray(jp, dtype=float)
        if jp.shape != (6,) or not np.isfinite(jp).all():
            raise ValueError("Expected six finite arm positions")
        self._target[:6] = np.clip(jp, *self._limits.T)

    def servo_cp(self, cp: NDArray[np.float64]) -> None:
        cp = np.asarray(cp, dtype=float)
        if cp.shape != (4, 4) or not np.isfinite(cp).all():
            raise ValueError("Expected a finite 4x4 pose")
        r = cp[:3, :3]
        if (not np.allclose(cp[3], [0, 0, 0, 1]) or np.linalg.det(r) <= 0
                or not np.allclose(r.T @ r, np.eye(3), atol=1e-7)):
            raise ValueError("Expected an SE(3) transform")
        self.servo_jp(self._inverse(cp, self._target[:6].copy()))

    def move_jp(self, jp: NDArray[np.float64]) -> None:
        self.servo_jp(jp)

    def move_cp(self, cp: NDArray[np.float64]) -> None:
        self.servo_cp(cp)
