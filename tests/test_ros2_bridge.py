"""CRTK ROS 2 topic and message checks that run without a ROS installation."""
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dvrk_tissue_recovery import DVRKTissueEnv
from dvrk_tissue_recovery.crtk import ros2_bridge
from dvrk_tissue_recovery.crtk.ros2_bridge import ROS2Bridge


def test_dictionary_snapshot_without_ros(monkeypatch):
    monkeypatch.setitem(sys.modules, "rclpy", None)
    env = DVRKTissueEnv()
    bridge = ROS2Bridge(env.arm, "/cart/PSM2/")
    assert not bridge.attach(object())
    obs = env.step()
    payloads = bridge.publish()
    assert json.loads(json.dumps(payloads, allow_nan=False)) == payloads
    prefix = "/cart/PSM2/"
    assert bridge.topics["servo_cp"] == prefix + "servo_cp"
    assert bridge.topics["jaw/servo_jp"] == prefix + "jaw/servo_jp"
    header = {"frame_id": "world", "stamp": {"sec": 0, "nanosec": 10000000}}
    js = payloads[prefix + "measured_js"]
    assert js["header"] == header
    assert js["name"] == ["yaw", "pitch", "insertion", "roll", "wrist_pitch", "wrist_yaw"]
    for key, values in (("position", obs.joint_pos), ("velocity", obs.joint_vel),
                        ("effort", obs.joint_effort)):
        np.testing.assert_array_equal(js[key], values)
    jaw = payloads[prefix + "jaw/measured_js"]
    assert jaw["name"] == ["jaw"] and jaw["position"] == [obs.jaw_pos]
    assert jaw["effort"] == [obs.jaw_effort]
    cp = payloads[prefix + "measured_cp"]
    assert cp["header"] == header
    assert cp["pose"]["position"]["z"] == obs.ee_pose[2, 3]
    q = [cp["pose"]["orientation"][k] for k in "xyzw"]
    np.testing.assert_allclose(Rotation.from_quat(q).as_matrix(), obs.ee_pose[:3, :3], atol=1e-12)
    local = payloads[prefix + "local/measured_cp"]
    assert local["header"]["frame_id"] == "trocar"
    assert local["pose"]["position"]["z"] == pytest.approx(-obs.ee_pose[2, 3])
    assert payloads[prefix + "operating_state"] == dict(
        header=header, state="ENABLED", is_homed=True, is_busy=False)


def test_pose_joint_and_jaw_commands():
    env = DVRKTissueEnv()
    arm = env.arm
    bridge = ROS2Bridge(arm)
    pose = bridge.snapshot()["/PSM1/measured_cp"]
    pose["pose"]["position"]["z"] -= .001
    bridge.dispatch("/PSM1/servo_cp", pose)
    cp = arm.setpoint_cp()[0]
    assert cp[2, 3] == pytest.approx(pose["pose"]["position"]["z"])
    goal = arm.setpoint_js()[0]
    goal[2] -= .001
    message = SimpleNamespace(name=bridge.joint_names[::-1], position=goal[::-1])
    bridge.dispatch("/PSM1/servo_jp", message)
    np.testing.assert_array_equal(arm.setpoint_js()[0], goal)
    bridge.dispatch("/PSM1/jaw/servo_jp", {"position": [.1]})
    env.step()
    np.testing.assert_allclose(env.data.ctrl[6:], [.1, -.1])
    handle = bridge.dispatch("/PSM1/jaw/move_jp", SimpleNamespace(position=[.12]))
    assert bridge.snapshot()["/PSM1/operating_state"]["is_busy"]
    assert handle.wait()
    assert not bridge.snapshot()["/PSM1/operating_state"]["is_busy"]
    bridge.dispatch("/PSM1/jaw/servo_jf", {"effort": [-.001]})
    env.step()
    np.testing.assert_allclose(env.data.actuator_force[6:], [-.0005, .0005])
    assert bridge.dispatch("/PSM1/state_command", {"string": "disable"})
    state = bridge.snapshot()["/PSM1/operating_state"]
    assert state["state"] == "DISABLED" and not state["is_homed"]
    with pytest.raises(RuntimeError):
        bridge.dispatch("/PSM1/servo_jp", message)
    assert bridge.dispatch("/PSM1/state_command", SimpleNamespace(string="enable"))
    assert bridge.dispatch("/PSM1/state_command", {"string": "home"})


def test_bridge_rejects_invalid_commands():
    bridge = ROS2Bridge(DVRKTissueEnv().arm)
    for topic, payload in (
        ("/PSM2/servo_jp", {"position": [0.] * 6}),
        ("/PSM1/servo_jp", {"name": ["yaw"] * 6, "position": [0.] * 6}),
        ("/PSM1/servo_cp", {"header": {"frame_id": "other"}}),
        ("/PSM1/servo_cp", {"pose": {}}),
        ("/PSM1/state_command", {"string": "_cancel"}),
        ("/PSM1/jaw/servo_jp", {"position": [0., .1]}),
    ):
        with pytest.raises(ValueError):
            bridge.dispatch(topic, payload)


def test_attached_node_publishes_messages_and_receives_callbacks(monkeypatch):
    def message():
        return SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace()),
                               pose=SimpleNamespace(position=SimpleNamespace(),
                                                    orientation=SimpleNamespace()))

    kinds = {kind: Mock(side_effect=message) for kind in
             ("JointState", "PoseStamped", "OperatingState", "StringStamped")}
    event_qos = object()
    monkeypatch.setattr(ros2_bridge, "_ros_types", lambda: (kinds, event_qos))
    env = DVRKTissueEnv()
    bridge = ROS2Bridge(env.arm)
    node = Mock()
    publishers = {}

    def publisher(kind, topic, qos):
        publishers[topic] = Mock()
        return publishers[topic]

    node.create_publisher.side_effect = publisher
    assert bridge.attach(node)
    callbacks = {call.args[1]: call.args[2] for call in node.create_subscription.call_args_list}
    for topic in ("measured_js", "jaw/measured_js", "jaw/setpoint_js"):
        node.create_publisher.assert_any_call(kinds["JointState"], f"/PSM1/{topic}", 10)
    node.create_publisher.assert_any_call(kinds["PoseStamped"], "/PSM1/measured_cp", 10)
    node.create_publisher.assert_any_call(kinds["OperatingState"], "/PSM1/operating_state", event_qos)
    for topic, kind, depth in (("servo_cp", "PoseStamped", 1), ("servo_jp", "JointState", 1),
                               ("jaw/servo_jp", "JointState", 1), ("jaw/move_jp", "JointState", 10),
                               ("state_command", "StringStamped", 10)):
        path = f"/PSM1/{topic}"
        node.create_subscription.assert_any_call(kinds[kind], path, callbacks[path], depth)
    payloads = bridge.publish()
    pose = publishers["/PSM1/measured_cp"].publish.call_args.args[0]
    assert pose.header.frame_id == "world" and pose.header.stamp.sec == 0
    assert pose.pose.orientation.w == payloads["/PSM1/measured_cp"]["pose"]["orientation"]["w"]
    pose.pose.position.z -= .001
    callbacks["/PSM1/servo_cp"](pose)
    assert env.arm.setpoint_cp()[0][2, 3] == pytest.approx(pose.pose.position.z)
    callbacks["/PSM1/servo_jp"](SimpleNamespace(position=[]))
    node.get_logger.return_value.warning.assert_called_once()
