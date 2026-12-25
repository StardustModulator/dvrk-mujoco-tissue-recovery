"""Optional ROS 2 bridge for a subset of dvrk_simulator_base arm topics.

Use snapshot() and dispatch() directly with ROS-shaped dictionaries, or
attach() to a caller-owned rclpy node. Spin the node and call publish()
after each simulation step on the same thread. The bridge owns no clock.
"""
from __future__ import annotations

from collections.abc import Mapping
from functools import partial

import numpy as np
from scipy.spatial.transform import Rotation

from ..contracts import CRTKArmProtocol, JointState

JOINT_NAMES = ("yaw", "pitch", "insertion", "roll", "wrist_pitch", "wrist_yaw")
PUBLISHERS = {
    "measured_js": "JointState",
    "setpoint_js": "JointState",
    "measured_cp": "PoseStamped",
    "setpoint_cp": "PoseStamped",
    "local/measured_cp": "PoseStamped",
    "jaw/measured_js": "JointState",
    "jaw/setpoint_js": "JointState",
    "operating_state": "OperatingState",
}
SUBSCRIPTIONS = {
    "servo_jp": "JointState",
    "move_jp": "JointState",
    "servo_cp": "PoseStamped",
    "move_cp": "PoseStamped",
    "jaw/servo_jp": "JointState",
    "jaw/move_jp": "JointState",
    "jaw/servo_jf": "JointState",
    "state_command": "StringStamped",
}


def _header(time: float, frame: str) -> dict:
    sec, nanosec = divmod(round(time * 1e9), 10**9)
    return {"frame_id": frame, "stamp": {"sec": sec, "nanosec": nanosec}}


def _joint_state(js: JointState, names: tuple[str, ...], frame: str) -> dict:
    jp, jv, jf, time = js
    return dict(header=_header(time, frame), name=list(names), position=jp.tolist(),
                velocity=jv.tolist(), effort=jf.tolist())


def _pose_stamped(sample, frame: str) -> dict:
    cp, time = sample
    xyzw = Rotation.from_matrix(cp[:3, :3]).as_quat()
    return dict(header=_header(time, frame),
                pose=dict(position=dict(zip("xyz", cp[:3, 3].tolist())),
                          orientation=dict(zip("xyzw", xyzw.tolist()))))


def _get(message, field, default=None):
    if isinstance(message, Mapping):
        return message.get(field, default)
    return getattr(message, field, default)


def _decode_pose(message, frame: str) -> np.ndarray:
    if _get(_get(message, "header"), "frame_id") not in (None, "", frame):
        raise ValueError(f"Expected a pose in frame {frame!r}")
    pose = _get(message, "pose", message)
    position = _get(pose, "position")
    orientation = _get(pose, "orientation")
    cp = np.eye(4)
    cp[:3, 3] = [_get(position, key) for key in "xyz"]
    xyzw = np.array([_get(orientation, key) for key in "xyzw"], dtype=float)
    if not np.isfinite(cp).all() or not np.isfinite(xyzw).all():
        raise ValueError("Missing or nonfinite pose components")
    cp[:3, :3] = Rotation.from_quat(xyzw).as_matrix()
    return cp


def _ros_types():
    from crtk_msgs.msg import OperatingState, StringStamped
    from geometry_msgs.msg import PoseStamped
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import JointState

    event_qos = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                           reliability=ReliabilityPolicy.RELIABLE)
    return {cls.__name__: cls for cls in (OperatingState, StringStamped, PoseStamped, JointState)}, event_qos


def _fill(message, fields: dict):
    """Populate nested ROS message fields, including Header and Time."""
    for name, value in fields.items():
        if isinstance(value, dict):
            _fill(getattr(message, name), value)
        else:
            setattr(message, name, value)
    return message


class ROS2Bridge:
    """Expose one arm at /PSM1 by default. All timestamps are simulator time."""

    def __init__(self, arm: CRTKArmProtocol, namespace: str = "PSM1", *,
                 frame_id: str = "world", base_frame: str = "trocar",
                 joint_names: tuple[str, ...] = JOINT_NAMES):
        self.arm = arm
        self.frame_id, self.base_frame = frame_id, base_frame
        self.joint_names = tuple(joint_names)
        if len(joint_names) != 6 or len(set(joint_names)) != 6:
            raise ValueError("Expected six distinct joint names")
        self._prefix = "/" + namespace.strip("/") + "/"
        if self._prefix == "//":
            raise ValueError("Expected an arm namespace")
        self.topics = {key: self._prefix + key for key in PUBLISHERS | SUBSCRIPTIONS}
        self._publishers = {}
        self._subscriptions = []

    def snapshot(self) -> dict[str, dict]:
        """Return synchronized, JSON-serializable ROS payloads by absolute topic."""
        arm, frame = self.arm, self.frame_id
        measured = arm.measured_js()
        return {
            self.topics["measured_js"]: _joint_state(measured, self.joint_names, frame),
            self.topics["setpoint_js"]: _joint_state(arm.setpoint_js(), self.joint_names, frame),
            self.topics["measured_cp"]: _pose_stamped(arm.measured_cp(), frame),
            self.topics["setpoint_cp"]: _pose_stamped(arm.setpoint_cp(), frame),
            self.topics["local/measured_cp"]: _pose_stamped(arm.local.measured_cp(), self.base_frame),
            self.topics["jaw/measured_js"]: _joint_state(arm.jaw.measured_js(), ("jaw",), frame),
            self.topics["jaw/setpoint_js"]: _joint_state(arm.jaw.setpoint_js(), ("jaw",), frame),
            self.topics["operating_state"]: dict(header=_header(measured[-1], frame),
                                                 state=arm.operating_state(),
                                                 is_homed=arm.is_homed(), is_busy=arm.is_busy()),
        }

    def dispatch(self, topic: str, message):
        """Route a dictionary or ROS message. Return the command's result."""
        key = topic.removeprefix(self._prefix)
        if key not in SUBSCRIPTIONS:
            raise ValueError(f"Unknown command topic {topic!r}")
        if key == "state_command":
            command = str(_get(message, "string", "")).strip().lower()
            if command not in ("enable", "disable", "home", "hold", "free"):
                raise ValueError(f"Unsupported state command {command!r}")
            return getattr(self.arm, command)()
        if key.startswith("jaw/"):
            field = "effort" if key == "jaw/servo_jf" else "position"
            return getattr(self.arm.jaw, key.split("/")[1])(_get(message, field))
        if key.endswith("_cp"):
            return getattr(self.arm, key)(_decode_pose(message, self.frame_id))
        values = np.asarray(_get(message, "position"), dtype=float)
        names = tuple(_get(message, "name", ()))
        if values.shape != (6,):
            raise ValueError("Expected six joint positions")
        if names and names != tuple("012345"):
            if len(names) != 6 or set(names) != set(self.joint_names):
                raise ValueError("Joint names do not match the arm")
            values = values[[names.index(name) for name in self.joint_names]]
        return getattr(self.arm, key)(values)

    def attach(self, node) -> bool:
        """Connect a ROS 2 node. Missing ROS packages leave dictionary mode active."""
        if self._publishers:
            raise RuntimeError("Bridge is already attached")
        try:
            messages, event_qos = _ros_types()
        except ImportError:
            return False
        for key, kind in PUBLISHERS.items():
            topic = self.topics[key]
            qos = event_qos if key == "operating_state" else 10
            publisher = node.create_publisher(messages[kind], topic, qos)
            self._publishers[topic] = (publisher, messages[kind])
        for key, kind in SUBSCRIPTIONS.items():
            topic = self.topics[key]
            callback = partial(self._receive, node, topic)
            self._subscriptions.append(node.create_subscription(
                messages[kind], topic, callback, 1 if "servo_" in key else 10))
        return True

    def _receive(self, node, topic, message):
        try:
            self.dispatch(topic, message)
        except (ValueError, TypeError, RuntimeError) as exc:
            node.get_logger().warning(f"Rejected {topic} command: {exc}")

    def publish(self) -> dict[str, dict]:
        """Publish if attached and always return the dictionary snapshot."""
        payloads = self.snapshot()
        for topic, (publisher, cls) in self._publishers.items():
            publisher.publish(_fill(cls(), payloads[topic]))
        return payloads
