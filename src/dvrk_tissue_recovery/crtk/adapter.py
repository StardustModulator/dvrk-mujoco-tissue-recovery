"""Clocked CRTK-compatible arm and jaw with NumPy SE(3) poses."""
from __future__ import annotations

from collections.abc import Callable
from math import ceil, isclose, isfinite, radians

import numpy as np
from scipy.spatial.transform import Rotation

from ..contracts import JointState, JointValues, Sample, Vector

# Per-blade task targets, distinct from the mechanical hinge limits.
JAW_CLOSE = .038
JAW_OPEN = .24


def _scalar(value: float | Vector) -> float:
    a = np.asarray(value, dtype=float)
    if a.shape not in ((), (1,)) or not np.isfinite(a).all():
        raise ValueError("Expected one finite jaw value")
    return float(a.item())


def _six(value: Vector) -> Vector:
    a = np.asarray(value, dtype=float)
    if a.shape != (6,) or not np.isfinite(a).all():
        raise ValueError("Expected six finite components")
    return a


def _pose(value: Vector) -> Vector:
    cp = np.asarray(value, dtype=float)
    if cp.shape != (4, 4) or not np.isfinite(cp).all():
        raise ValueError("Expected a finite 4x4 pose")
    r = cp[:3, :3]
    if (not np.allclose(cp[3], [0, 0, 0, 1]) or np.linalg.det(r) <= 0
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-7, rtol=0)):
        raise ValueError("Expected an SE(3) transform")
    return cp


class MoveHandle:
    """A single smooth trajectory. Only env.step() advances its setpoint.

    wait() pumps that same clock, with a timeout in simulation seconds.
    Completion means the final setpoint was sent. Contact and finite drive
    gains can leave a tracking error. Superseded moves return False.
    """

    def __init__(self, arm: CRTKArm, duration: float, apply: Callable[[float], None]):
        self._arm = arm
        self._apply = apply
        self._ticks = max(2, ceil(duration / arm._dt))
        self._tick = 0
        self._cancelled = False

    def _advance(self) -> None:
        self._tick += 1
        t = self._tick / self._ticks
        self._apply(t * t * (3. - 2. * t))

    def is_busy(self) -> bool:
        return not self._cancelled and self._tick < self._ticks

    def wait(self, is_busy: bool = False, timeout: float = 30.) -> bool:
        if not isfinite(timeout) or timeout < 0.:
            raise ValueError("Expected a finite nonnegative timeout")
        if is_busy:
            return self.is_busy()
        deadline = self._arm._time + timeout
        while self.is_busy() and self._arm._time + self._arm._dt <= deadline + 1e-12:
            if self._arm._step is None:
                raise RuntimeError("Blocking moves require a simulator step callback")
            self._arm._step()
        return not self.is_busy() and not self._cancelled


class CRTKLocal:
    """Tool pose in the moving trocar frame."""

    def __init__(self, arm: CRTKArm):
        self._arm = arm

    def measured_cp(self, extra: bool = True) -> Sample | Vector:
        return self._arm._sample(self._arm._local, extra)


class CRTKJaw:
    """Mirrored hinges, with position (q1 - q2)/2 in radians per blade.

    close() and open() select the strip grasp and initial opening. The
    dvrk_python virtual -20 and +60 degree commands select those same poses.
    Other angles must lie within the physical hinge range.
    """

    def __init__(self, arm: CRTKArm, limits: tuple[float, float]):
        self._arm = arm
        self._limits = limits
        self._move: MoveHandle | None = None
        self._torque: float | None = None

    def measured_js(self, extra: bool = True) -> JointState | JointValues:
        return self._arm._js(slice(6, 7), extra)

    def measured_jp(self, extra: bool = True) -> Sample | Vector:
        return self._arm._sample(self._arm._pos[6:], extra)

    def measured_jv(self, extra: bool = True) -> Sample | Vector:
        return self._arm._sample(self._arm._vel[6:], extra)

    def measured_jf(self, extra: bool = True) -> Sample | Vector:
        return self._arm._sample(self._arm._effort[6:], extra)

    def setpoint_js(self) -> JointState:
        return (self._arm._target[6:].copy(), np.zeros(1),
                np.array([self._torque or 0.]), self._arm._time)

    def _angle(self, value: float | Vector) -> float:
        angle = _scalar(value)
        if isclose(angle, radians(-20), abs_tol=1e-7):
            return JAW_CLOSE
        if isclose(angle, radians(60), abs_tol=1e-7):
            return JAW_OPEN
        if not self._limits[0] <= angle <= self._limits[1]:
            raise ValueError(f"Jaw angle outside hinge limits {self._limits} rad")
        return angle

    def _cancel(self) -> None:
        if self._move is not None:
            self._move._cancelled = True
            self._move = None
        if self._torque is not None:
            self._arm._target[6] = self._arm._pos[6]
            self._torque = None

    def servo_jp(self, jp: float | Vector) -> None:
        self._arm._require_enabled()
        angle = self._angle(jp)
        self._cancel()
        self._arm._target[6] = angle

    def move_jp(self, jp: float | Vector) -> MoveHandle:
        self._arm._require_enabled()
        angle = self._angle(jp)
        self._cancel()
        start = self._arm._target[6]
        delta = angle - start

        def apply(u):
            self._arm._target[6] = start + u * delta

        # A full task pinch takes 150 ms at the default command rate.
        duration = .15 * abs(delta) / (JAW_OPEN - JAW_CLOSE)
        self._move = MoveHandle(self._arm, duration, apply)
        return self._move

    def servo_jf(self, jf: float | Vector) -> None:
        self._arm._require_enabled()
        torque = _scalar(jf)
        self._cancel()
        self._torque = torque

    def close(self) -> MoveHandle:
        return self.move_jp(JAW_CLOSE)

    def open(self, angle: float | None = None) -> MoveHandle:
        return self.move_jp(JAW_OPEN if angle is None else angle)


class CRTKArm:
    """SI units, world-frame tool kinematics and one latched motor sample.

    Measurements default to extra=True and append simulation time in seconds.
    With extra=False, measured_js returns (position, velocity, effort) and
    other measured_* calls return just the array. All arrays are copies.
    Arm and jaw moves run independently and are preempted per channel.
    """

    def __init__(self, forward: Callable[[Vector], Vector],
                 inverse: Callable[[Vector, Vector], Vector], home: Vector, limits: Vector,
                 *, dt: float = .01, step: Callable[[], object] | None = None,
                 jaw_limits: tuple[float, float] = (0., .69813)):
        self._forward = forward
        self._inverse = inverse
        self._dt, self._step = dt, step
        self._home = home.copy()
        self._limits = limits.copy()
        self._target = self._home.copy()
        self._jaw = CRTKJaw(self, jaw_limits)
        self._local_frame = CRTKLocal(self)
        self._enabled = self._homed = False
        self._move: MoveHandle | None = None
        self._wrench: Vector | None = None
        self._publish(self._home, np.zeros(7), np.zeros(7), 0., forward(home[:6]),
                      np.eye(4), np.eye(6), np.zeros(6))

    @property
    def jaw(self) -> CRTKJaw:
        return self._jaw

    @property
    def local(self) -> CRTKLocal:
        return self._local_frame

    def _publish(self, pos: Vector, vel: Vector, effort: Vector, time: float,
                 pose: Vector, base: Vector, jacobian: Vector, base_twist: Vector) -> None:
        self._pos, self._vel, self._effort = pos.copy(), vel.copy(), effort.copy()
        self._time = float(time)
        self._pose = pose.copy()
        self._local = np.linalg.solve(base, pose)
        self._jacobian = jacobian.copy()
        self._base_twist = base_twist.copy()
        if self._wrench is not None:
            self._target[:6] = pos[:6]
        if self.jaw._torque is not None:
            self._target[6] = pos[6]

    def _sample(self, value: Vector, extra: bool) -> Sample | Vector:
        return (value.copy(), self._time) if extra else value.copy()

    def _js(self, index: slice, extra: bool) -> JointState | JointValues:
        values = self._pos[index].copy(), self._vel[index].copy(), self._effort[index].copy()
        return (*values, self._time) if extra else values

    def _require_enabled(self) -> None:
        if not self._enabled:
            raise RuntimeError("Arm is disabled")

    def _cancel(self) -> None:
        if self._move is not None:
            self._move._cancelled = True
            self._move = None
        self._wrench = None

    def _advance(self) -> tuple[Vector, Vector | None, float | None]:
        """Sample the next position and optional arm/jaw drive efforts."""
        for channel in (self, self.jaw):
            if channel._move is not None:
                channel._move._advance()
                if not channel._move.is_busy():
                    channel._move = None
        effort = self.setpoint_js()[2] if self._wrench is not None else None
        return self._target.copy(), effort, self.jaw._torque

    def operating_state(self) -> str:
        return "ENABLED" if self._enabled else "DISABLED"

    def is_homed(self) -> bool:
        return self._homed

    def is_busy(self) -> bool:
        return self._move is not None or self.jaw._move is not None

    def enable(self, timeout: float = 0.0) -> bool:
        if not self._enabled:
            self._enabled = True
            self.hold()
        return True

    def disable(self, timeout: float = 0.0) -> bool:
        self.free()
        self._enabled = self._homed = False
        return True

    def home(self, timeout: float = 0.0) -> bool:
        if not self.hold():
            return False
        self._target[:] = self._home
        self._homed = True
        return True

    def hold(self) -> bool:
        """Cancel both moves and latch the current measured joint positions."""
        if not self._enabled:
            return False
        self._cancel()
        self.jaw._cancel()
        self._target[:] = self._pos
        return True

    def free(self) -> bool:
        """Release both drives to zero effort while remaining enabled."""
        if not self.hold():
            return False
        self._wrench = np.zeros(6)
        self.jaw._torque = 0.
        return True

    def measured_js(self, extra: bool = True) -> JointState | JointValues:
        return self._js(slice(6), extra)

    def measured_jp(self, extra: bool = True) -> Sample | Vector:
        return self._sample(self._pos[:6], extra)

    def measured_jv(self, extra: bool = True) -> Sample | Vector:
        return self._sample(self._vel[:6], extra)

    def measured_jf(self, extra: bool = True) -> Sample | Vector:
        return self._sample(self._effort[:6], extra)

    def measured_cp(self, extra: bool = True) -> Sample | Vector:
        return self._sample(self._pose, extra)

    def local_measured_cp(self, extra: bool = True) -> Sample | Vector:
        return self.local.measured_cp(extra)

    def measured_cv(self, extra: bool = True) -> Sample | Vector:
        """World twist at the tool center, linear then angular."""
        return self._sample(self._jacobian @ self._vel[:6] + self._base_twist, extra)

    def measured_cf(self, extra: bool = True) -> Sample | Vector:
        # Motor-side estimate in world coordinates. Limit singular amplification.
        wrench = np.linalg.lstsq(self._jacobian.T, self._effort[:6], rcond=1e-4)[0]
        return self._sample(wrench, extra)

    def setpoint_js(self) -> JointState:
        effort = np.zeros(6) if self._wrench is None else self._jacobian.T @ self._wrench
        return self._target[:6].copy(), np.zeros(6), effort, self._time

    def setpoint_cp(self) -> Sample:
        return self._forward(self._target[:6]), self._time

    def servo_jp(self, jp: Vector) -> None:
        self._require_enabled()
        goal = np.clip(_six(jp), *self._limits.T)
        self._cancel()
        self._target[:6] = goal

    def servo_cp(self, cp: Vector) -> None:
        self._require_enabled()
        self.servo_jp(self._inverse(_pose(cp), self._target[:6].copy()))

    def servo_cv(self, cv: Vector) -> None:
        """Integrate one control tick of world twist using differential IK."""
        self._require_enabled()
        relative = _six(cv) - self._base_twist
        qdot = np.linalg.lstsq(self._jacobian, relative, rcond=1e-4)[0]
        self.servo_jp(self._target[:6] + self._dt * qdot)

    def servo_cf(self, cf: Vector) -> None:
        """Latch a world tool wrench [N, N m] mapped to drives by J.T each tick."""
        self._require_enabled()
        wrench = _six(cf).copy()
        self._cancel()
        self._target[:6] = self._pos[:6]
        self._wrench = wrench

    def move_jp(self, jp: Vector) -> MoveHandle:
        self._require_enabled()
        start = self._target[:6].copy()
        delta = np.clip(_six(jp), *self._limits.T) - start
        self._cancel()

        def apply(u):
            self._target[:6] = start + u * delta

        # Cubic interpolation has peak slope 1.5. Units are rad/s and m/s.
        duration = 1.5 * np.max(abs(delta) / [1., 1., .05, 2., 2., 2.])
        self._move = MoveHandle(self, duration, apply)
        return self._move

    def move_cp(self, cp: Vector) -> MoveHandle:
        """Interpolate translation and shortest-arc orientation in world space."""
        self._require_enabled()
        goal = _pose(cp)
        start, _ = self.setpoint_cp()
        delta = goal[:3, 3] - start[:3, 3]
        rotvec = Rotation.from_matrix(goal[:3, :3] @ start[:3, :3].T).as_rotvec()
        self._cancel()

        def apply(u):
            pose = start.copy()
            pose[:3, 3] += u * delta
            pose[:3, :3] = Rotation.from_rotvec(u * rotvec).as_matrix() @ start[:3, :3]
            self._target[:6] = self._inverse(pose, self._target[:6].copy())

        duration = 1.5 * max(np.linalg.norm(delta) / .05, np.linalg.norm(rotvec) / 2.)
        self._move = MoveHandle(self, duration, apply)
        return self._move
