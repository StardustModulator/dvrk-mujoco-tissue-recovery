"""Run the frozen v5 controller as a CRTK client of one Classic PSM.

`crtk.ROS2Bridge` is the server side: it publishes the simulated arm. This is the
other side. It reads `measured_js`, `jaw/measured_js` and `measured_cp`, runs the
unmodified StripEstimator and StripController, and sends `servo_jp` (or `servo_cp`)
and `jaw/servo_jp`.

    CRTKClientBridge    the client, on any transport
    LoopbackBus         an in-process transport for tests, without ROS
    CRTKRecoveryNode    the same client as an rclpy node, if rclpy is installed

Status: ROS 2 and the dVRK stack are not installed where this was written. Only the
message handling and the loopback with the simulated arm were tested. The node has
run against stand-ins for rclpy, never against a ROS graph or an arm.

CRTK has no topic for the endoscope, so the caller supplies `vision`. The friction
calibration, force limits and vessel pose are those of the simulated bench. See
docs/ROS2_CRTK.md for what a real arm would need first.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from math import pi
from typing import Literal, Protocol

import numpy as np

from ..contracts import CBFCommand, CRTKObservation, EstimatorOutput, VisualEdgeObservation
from ..control.strip import StripController
from ..crtk import JAW_CLOSE, JAW_OPEN, ROS2Bridge
from ..crtk.ros2_bridge import (
    JOINT_NAMES, PUBLISHERS, SUBSCRIPTIONS, _decode_pose, _fill, _get, _joint_state, _pose_stamped,
)
from ..perception.observer import GeneralizedMomentumObserver
from ..perception.strip import StripEstimator
from .psm_kinematics import URDF_JOINTS, forward, inverse, jacobian, transform

try:
    from rclpy.node import Node
    from geometry_msgs.msg import PoseStamped
    from sensor_msgs.msg import JointState
except ImportError as error:
    ROS_IMPORT_ERROR: ImportError | None = error
    Node, MESSAGES = object, {}
else:
    ROS_IMPORT_ERROR = None
    MESSAGES = {"JointState": JointState, "PoseStamped": PoseStamped}

# The controller was tuned and frozen at this period.
CONTROL_DT_S = .01
# The three topics of one sample must come from the same cycle of the arm. Joints and
# a pose from different cycles would look like a moving trocar.
MAX_SKEW_S = .001
# A longer hole in the measurements ends the run. So does a setpoint this far ahead
# of the arm, as when an arm that is not enabled ignores its commands.
MAX_GAP_S = .10
MAX_LEAD_M = .005
# The camera counts as dark after three missed frames at 30 Hz.
MAX_FRAME_AGE_S = .10

# The controller's tool frame: the wrist yaw link, moved to the center of the pads.
PADS = transform((0., .0069, 0.))


@dataclass(frozen=True, eq=False)
class Convention:
    """How an endpoint's messages relate to the units and frames of the controller."""

    # The `jaw` angle over the angle of one blade.
    jaw_ratio: float
    # The frame of measured_cp, relative to wrist_yaw_link.
    tip: np.ndarray
    # From the frame that measured_cp refers to, to the controller's world. There the
    # RCM is the origin at rest, and +Z is the direction of insertion.
    world: np.ndarray
    # The header frame of measured_cp. "{arm}" stands for the last part of the namespace.
    frame_id: str


# What crtk.ROS2Bridge publishes. The closed loop was tested with this one.
SIM_BRIDGE = Convention(1., PADS, np.eye(4), "world")
# What the official URDF and the dVRK sources describe: the full opening angle, a tool
# tip on the wrist yaw axis, and an upright base. Never tried on an arm.
CLASSIC_PSM = Convention(
    1. / URDF_JOINTS["jaw_1"].mimic[1],
    transform(URDF_JOINTS["tool_tip"].xyz, URDF_JOINTS["tool_tip"].rpy),
    transform(rpy=(pi, 0., 0.)), "{arm}_base")

Vision = Callable[[float], VisualEdgeObservation]
Reference = Callable[[CRTKObservation, EstimatorOutput], np.ndarray]


class Transport(Protocol):
    """All that the client needs from a middleware. `kind` is a ROS message name."""

    def advertise(self, topic: str, kind: str) -> Callable[[dict], None]: ...
    def subscribe(self, topic: str, kind: str, callback: Callable) -> None: ...


class LoopbackBus:
    """Deliver each message to its subscribers at once, in the same thread."""

    def __init__(self) -> None:
        self.kinds: dict[str, str] = {}
        self._callbacks: dict[str, list[Callable]] = defaultdict(list)

    def _declare(self, topic: str, kind: str) -> None:
        # ROS never connects two endpoints of different types. Fail loudly instead.
        if self.kinds.setdefault(topic, kind) != kind:
            raise TypeError(f"{topic} carries {self.kinds[topic]}, not {kind}")

    def advertise(self, topic: str, kind: str) -> Callable[[dict], None]:
        self._declare(topic, kind)
        return partial(self.publish, topic)

    def subscribe(self, topic: str, kind: str, callback: Callable) -> None:
        self._declare(topic, kind)
        self._callbacks[topic].append(callback)

    def publish(self, topic: str, message) -> None:
        for callback in self._callbacks[topic]:
            callback(message)

    def serve(self, server: ROS2Bridge) -> Callable[[], None]:
        """Connect the simulated arm. Call the result after each simulation step."""
        for key, kind in SUBSCRIPTIONS.items():
            self.subscribe(server.topics[key], kind, partial(server.dispatch, server.topics[key]))
        publishers = {server.topics[key]: self.advertise(server.topics[key], kind)
                      for key, kind in PUBLISHERS.items()}

        def publish() -> None:
            for topic, message in server.snapshot().items():
                publishers[topic](message)

        return publish


def scripted_reference(obs: CRTKObservation, est: EstimatorOutput) -> np.ndarray:
    """The benchmark's nominal task: close on the edge, then pull at 20 mm/s."""
    jaw = np.clip(.038 + 1.6 * (obs.jaw_pos - .16), .038, .24)
    return np.array([0., 0., -.020 if est.contact_detected else 0., jaw])


def v5_estimator() -> StripEstimator:
    """The primary v5 estimator. Its friction model was fitted to the simulated arm."""
    from ..bench.calibration import load_calibration

    return StripEstimator(observer=GeneralizedMomentumObserver(
        observer_mode="calibrated", friction=load_calibration()))


def v5_controller() -> StripController:
    """The primary v5 controller, with the vessel at its planned pose."""
    return StripController(recovery=True, regrasp_mode="staged")


def _joints(message, names: tuple[str, ...]) -> tuple[tuple[str, ...], np.ndarray, float]:
    """Names as sent, position, velocity and effort as rows, and the time in seconds."""
    sent = tuple(_get(message, "name") or ())
    # dVRK configurations call the same joints outer_yaw, outer_pitch and so on.
    known = tuple(name.removeprefix("outer_") for name in sent)
    if sent and known != names and known != tuple(map(str, range(len(names)))):
        raise ValueError(f"expected joints {names}, got {sent}")
    rows = [np.asarray(_get(message, key), dtype=float) for key in ("position", "velocity", "effort")]
    if any(row.shape != (len(names),) or not np.isfinite(row).all() for row in rows):
        raise ValueError(f"expected {len(names)} finite positions, velocities and efforts")
    return sent, np.stack(rows), _stamp(message)


def _stamp(message) -> float:
    stamp = _get(_get(message, "header"), "stamp")
    return _get(stamp, "sec") + _get(stamp, "nanosec") / 1e9


class CRTKClientBridge:
    """Turn CRTK measurements into v5 observations, and v5 commands into setpoints.

    Call `step` at 100 Hz. It runs the controller once per new sample and returns
    its command, or None if it sent nothing. After an invalid message, a hole in the
    data or a setpoint that runs away from the arm, `fault` holds the reason and the
    client stays silent until `reset`. The arm then keeps its last setpoint.

    The client only streams setpoints. Powering, homing and enabling the arm and
    engaging the tool remain with the operator.
    """

    def __init__(self, transport: Transport, vision: Vision, *, namespace: str = "/PSM1",
                 convention: Convention = CLASSIC_PSM, frame_id: str | None = None,
                 command: Literal["servo_jp", "servo_cp"] = "servo_jp",
                 reference: Reference = scripted_reference,
                 estimator: StripEstimator | None = None,
                 controller: StripController | None = None) -> None:
        if command not in ("servo_jp", "servo_cp"):
            raise ValueError("Expected command 'servo_jp' or 'servo_cp'")
        namespace = "/" + namespace.strip("/")
        if namespace == "/":
            raise ValueError("Expected an arm namespace")
        self.convention = convention
        self.frame_id = (convention.frame_id.format(arm=namespace.rsplit("/", 1)[-1])
                         if frame_id is None else frame_id)
        self.vision, self.reference = vision, reference
        self.estimator = v5_estimator() if estimator is None else estimator
        self.controller = v5_controller() if controller is None else controller
        self._to_pads = np.linalg.solve(convention.tip, PADS)
        self.reset()

        self._decoders = {
            "measured_js": partial(_joints, names=JOINT_NAMES),
            "jaw/measured_js": partial(_joints, names=("jaw",)),
            "measured_cp": lambda message: (_decode_pose(message, self.frame_id), _stamp(message)),
        }
        self._command = command
        self._publish = {key: transport.advertise(f"{namespace}/{key}", SUBSCRIPTIONS[key])
                         for key in (command, "jaw/servo_jp")}
        for key in self._decoders:
            transport.subscribe(f"{namespace}/{key}", PUBLISHERS[key], partial(self._receive, key))

    def reset(self) -> None:
        """Operator reset. Clears a fault or a latched stop and starts from the measured pose."""
        self.fault: str | None = None
        self.observation: CRTKObservation | None = None
        self.estimate: EstimatorOutput | None = None
        self._latest: dict[str, tuple] = {}
        self._target: np.ndarray | None = None
        self._base: np.ndarray | None = None
        self._frame: tuple[float, float] | None = None
        self.estimator.reset()
        self.controller.operator_reset()

    def _receive(self, key: str, message) -> None:
        if self.fault:
            return
        try:
            self._latest[key] = self._decoders[key](message)
        except (TypeError, ValueError) as error:
            self.fault = f"invalid {key}: {error}"

    def step(self) -> CBFCommand | None:
        """Run the controller on the latest complete sample, if there is a new one."""
        if self.fault or len(self._latest) < len(self._decoders):
            return None
        stamps = [sample[-1] for sample in self._latest.values()]
        now = self._latest["measured_js"][-1]
        elapsed = CONTROL_DT_S if self.observation is None else now - self.observation.timestamp
        if elapsed == 0. or max(stamps) - min(stamps) > MAX_SKEW_S:
            return None  # Wait for the rest of the sample.
        if not 0. < elapsed <= MAX_GAP_S:
            self.fault = f"measurements jumped by {elapsed:.3f} s"
            return None
        obs, rcm = self._observe(now, elapsed)
        q = obs.joint_pos
        if self._target is None:
            self._target = q.copy()
        lead = np.linalg.norm(forward(self._target, PADS)[:3, 3] - forward(q, PADS)[:3, 3])
        if lead > MAX_LEAD_M:
            self.fault = f"the setpoint is {1000 * lead:.1f} mm ahead of the arm"
            return None

        est = self.estimator(obs)
        cmd = self.controller(obs, est, self.reference(obs, est))
        self.observation, self.estimate = obs, est
        # Integrate in the joint space of the arm, so the setpoint moves with the trocar.
        # Bound the step after a late sample.
        goal = forward(self._target, PADS)
        goal[:3, 3] += min(elapsed, 2 * CONTROL_DT_S) * rcm[:3, :3].T @ cmd.ee_vel_cmd
        self._target = inverse(goal, self._target, PADS)
        self._send(now, cmd)
        return cmd

    def _observe(self, now: float, elapsed: float) -> tuple[CRTKObservation, np.ndarray]:
        """The observation, and the pose of the RCM frame in the controller's world."""
        (_, (q, qd, effort), _), (_, jaw, _), (cp, _) = (self._latest[key] for key in self._decoders)
        ratio, world = self.convention.jaw_ratio, self.convention.world
        # The arm reports the same tool twice. The difference is the pose of its base.
        self._mount = cp @ np.linalg.inv(forward(q, self.convention.tip))
        rcm = world @ self._mount
        twist = (jacobian(q, PADS) @ qd).reshape(2, 3) @ rcm[:3, :3].T
        if self._base is not None:
            twist[0] += (rcm[:3, 3] - self._base) / elapsed
        self._base = rcm[:3, 3]
        position, velocity, torque = jaw[:, 0]
        return CRTKObservation(
            timestamp=now, joint_pos=q, joint_vel=qd, joint_effort=effort,
            ee_pose=world @ cp @ self._to_pads, ee_vel=twist.ravel(),
            # The conjugate torque scales inversely, since the power is the same.
            jaw_pos=float(position / ratio), jaw_vel=float(velocity / ratio),
            jaw_effort=float(torque * ratio), visual_edge=self._see(now)), rcm

    def _see(self, now: float) -> VisualEdgeObservation:
        """Put a new exposure on the clock of the arm, and drop one that is too old.

        The estimator takes slip and yield evidence only from an exposure whose time
        equals that of the sample. Rounding to nanoseconds would break this equality.
        """
        edge = self.vision(now)
        capture = edge.timestamp if edge.capture_timestamp_s is None else edge.capture_timestamp_s
        if now - capture > MAX_FRAME_AGE_S:
            return replace(edge, occluded=True, confidence=0.)
        if edge.capture_timestamp_s is None:
            return edge
        if self._frame is None or capture != self._frame[0]:
            self._frame = capture, now if abs(now - capture) < CONTROL_DT_S else capture
        return replace(edge, capture_timestamp_s=self._frame[1])

    def _send(self, now: float, cmd: CBFCommand) -> None:
        def joints(names, position):
            return _joint_state((position, np.empty(0), np.empty(0), now), names, self.frame_id)

        if self._command == "servo_jp":
            message = joints(self._latest["measured_js"][0], self._target)
        else:
            message = _pose_stamped((self._mount @ forward(self._target, self.convention.tip), now),
                                    self.frame_id)
        self._publish[self._command](message)
        # The task's pinch range, as in the simulator.
        jaw = self.convention.jaw_ratio * np.clip(cmd.jaw_pos_cmd, JAW_CLOSE, JAW_OPEN)
        self._publish["jaw/servo_jp"](joints(self._latest["jaw/measured_js"][0], np.array([jaw])))


class _RosTransport:
    def __init__(self, node: Node) -> None:
        self._node = node

    def advertise(self, topic: str, kind: str) -> Callable[[dict], None]:
        # A servo command replaces the one before it.
        publisher = self._node.create_publisher(MESSAGES[kind], topic, 1)
        return lambda payload: publisher.publish(_fill(MESSAGES[kind](), payload))

    def subscribe(self, topic: str, kind: str, callback: Callable) -> None:
        self._node.create_subscription(MESSAGES[kind], topic, callback, 10)


class CRTKRecoveryNode(Node):
    """`CRTKClientBridge` on a 100 Hz timer. Takes the same options.

    Use a single-threaded executor, because the callbacks share the client's state.
    """

    def __init__(self, vision: Vision, *, node_name: str = "psm_tissue_recovery", **options) -> None:
        if ROS_IMPORT_ERROR is not None:
            raise ImportError("CRTKRecoveryNode needs rclpy, sensor_msgs and geometry_msgs. "
                              "CRTKClientBridge runs without them") from ROS_IMPORT_ERROR
        super().__init__(node_name)
        self.client = CRTKClientBridge(_RosTransport(self), vision, **options)
        self._reported: str | None = None
        self.control_timer = self.create_timer(CONTROL_DT_S, self.control_tick)

    def control_tick(self) -> None:
        self.client.step()
        if self.client.fault != self._reported:
            self._reported = self.client.fault
            if self._reported:
                self.get_logger().error(f"Stopped sending commands: {self._reported}")
