"""The CRTK client against the simulated arm and recorded messages, without ROS 2.

ROS 2 is not installed in CI. The node tests use stand-ins for rclpy and the message
packages, so they check our wiring and field types and not a ROS graph.
"""
from array import array
from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
from importlib import import_module
import json
from math import pi
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dvrk_tissue_recovery import ros2
from dvrk_tissue_recovery.bench.integration import controller_factory, estimator_factory
from dvrk_tissue_recovery.contracts import (
    FaultSpec, RecoveryAction, SafetyTier, VisualEdgeObservation,
)
from dvrk_tissue_recovery.crtk import ROS2Bridge, ros2_bridge
from dvrk_tissue_recovery.crtk.ros2_bridge import JOINT_NAMES, _joint_state, _pose_stamped
from dvrk_tissue_recovery.perception.strip import StripEstimator
from dvrk_tissue_recovery.ros2 import crtk_node
from dvrk_tissue_recovery.ros2.crtk_node import (
    CLASSIC_PSM, PADS, SIM_BRIDGE, CRTKClientBridge, LoopbackBus,
)
from dvrk_tissue_recovery.ros2.psm_kinematics import forward, transform
from dvrk_tissue_recovery.sim import DVRKTissueEnv

MEASURED = {"measured_js": "JointState", "jaw/measured_js": "JointState",
            "measured_cp": "PoseStamped"}
HOME = np.array([0., 0., .12, 0., 0., 0.])


# --- The frozen controller through the messages.

def benchmark_loop():
    """The estimator, reference and controller as the v5 benchmark runs them."""
    estimate = estimator_factory(observer_mode="calibrated")
    control = controller_factory("sensorless_cbf_recovery", regrasp_mode="staged")

    def step(obs):
        est = estimate(obs)
        jaw = np.clip(.038 + 1.6 * (obs.jaw_pos - .16), .038, .24)
        return est, control(obs, est, np.array([0., 0., -.020 if est.contact_detected else 0., jaw]))

    return step


def on_message_time(obs):
    """The same observation with its times rounded to nanoseconds, as in a ROS stamp."""
    def rounded(time):
        return round(time * 1e9) / 1e9

    edge = obs.visual_edge
    return replace(obs, timestamp=rounded(obs.timestamp), visual_edge=replace(
        edge, capture_timestamp_s=rounded(edge.capture_timestamp_s)))


def shadow(fault, ticks, command):
    """Drive the simulated arm through the bus. Run the benchmark's own loop beside it.

    Both see the same plant at every tick, so any difference is due to the messages.
    """
    env = DVRKTissueEnv(plant_model="mismatched")
    try:
        obs = env.reset(fault)
        env.arm.hold()  # The client can only start from the measured pose.
        benchmark, unrounded = benchmark_loop(), benchmark_loop()
        bus = LoopbackBus()
        publish = bus.serve(ROS2Bridge(env.arm))
        client = CRTKClientBridge(bus, lambda time: obs.visual_edge, convention=SIM_BRIDGE,
                                  command=command)
        sent = {}
        for key in (command, "jaw/servo_jp"):
            bus.subscribe(f"/PSM1/{key}", "JointState" if key.endswith("jp") else "PoseStamped",
                          partial_store(sent, key))
        ticks_seen = []
        for _ in range(ticks):
            est, cmd = benchmark(on_message_time(obs))
            goal = env.arm.setpoint_cp()[0]
            goal[:3, 3] += env.dt * cmd.ee_vel_cmd
            messages = ROS2Bridge(env.arm).snapshot()
            sent.clear()
            publish()
            reply = client.step()
            assert reply is not None, client.fault
            ticks_seen.append(SimpleNamespace(
                obs=obs, est=est, cmd=cmd, goal=goal, setpoint=env.arm.setpoint_cp()[0],
                jaw=env.arm.jaw.setpoint_js()[0][0], unrounded=unrounded(obs)[1], client_obs=client.observation,
                client_est=client.estimate, reply=reply, messages=messages, sent=deepcopy(sent)))
            obs = env.step()
        return ticks_seen, env.evaluator.slip_occurred, env.evaluator.recovered
    finally:
        env.close()


def partial_store(store, key):
    return lambda message: store.__setitem__(key, message)


def check_shadow(ticks):
    for tick in ticks:
        a, b = tick.obs, tick.client_obs
        assert b.timestamp == pytest.approx(a.timestamp, abs=1e-9)
        for name in ("joint_pos", "joint_vel", "joint_effort"):
            np.testing.assert_array_equal(getattr(b, name), getattr(a, name))
        assert (b.jaw_pos, b.jaw_vel, b.jaw_effort) == (a.jaw_pos, a.jaw_vel, a.jaw_effort)
        np.testing.assert_allclose(b.ee_pose, a.ee_pose, atol=1e-9)
        assert tick.client_est.regime == tick.est.regime
        assert tick.client_est.contact_detected == tick.est.contact_detected
        assert tick.client_est.tension_hat_N == pytest.approx(tick.est.tension_hat_N, abs=1e-5)
        for name in ("recovery_action", "safety_tier", "retry_count", "qp_status", "cbf_active"):
            assert getattr(tick.reply, name) == getattr(tick.cmd, name)
        np.testing.assert_allclose(tick.reply.ee_vel_cmd, tick.cmd.ee_vel_cmd, atol=1e-6)
        # The setpoint that reached the arm is the one the benchmark would have set.
        np.testing.assert_allclose(tick.setpoint, tick.goal, atol=2e-8)
        assert tick.jaw == pytest.approx(np.clip(tick.cmd.jaw_pos_cmd, .038, .24), abs=1e-9)
    # Simulated time adds up rounding errors. A timer that ends on a tick, such as the
    # 0.64 s regrasp, can therefore end one tick later in the benchmark itself.
    assert sum(tick.unrounded.recovery_action != tick.cmd.recovery_action for tick in ticks) <= 1
    assert all(tick.unrounded.retry_count == tick.cmd.retry_count for tick in ticks)
    # The speed of the trocar is a difference of poses, so it is unknown at first.
    for tick in ticks[1:]:
        np.testing.assert_allclose(tick.client_obs.ee_vel, tick.obs.ee_vel, atol=5e-4)


@pytest.fixture(scope="module")
def wet_slip():
    return shadow(FaultSpec(wet_slip=True, wet_slip_mu=.10, wet_slip_time_s=.40), 190, "servo_jp")


def test_loopback_reproduces_the_v5_slip_recovery(wet_slip):
    ticks, slipped, recovered = wet_slip
    check_shadow(ticks)
    actions = [tick.reply.recovery_action for tick in ticks]
    assert slipped and recovered  # by the simulator's ground truth
    assert RecoveryAction.REGRASP in actions and actions[-1] is RecoveryAction.TRACK_POLICY
    assert ticks[-1].reply.retry_count == 1


def test_cartesian_loopback_follows_the_trocar_and_latches_the_blackout_stop():
    fault = FaultSpec(trocar_drift=True, trocar_drift_amp_m=.012, trocar_drift_freq_hz=.3,
                      visual_occlusion=True, occlusion_start_s=.15, occlusion_duration_s=2.)
    ticks, *_ = shadow(fault, 135, "servo_cp")
    check_shadow(ticks)
    last = ticks[-1].reply
    assert last.safety_tier is SafetyTier.TIER2_RASE_STOP and last.auto_resume_locked
    assert abs(ticks[-1].obs.ee_pose[1, 3] - ticks[0].obs.ee_pose[1, 3]) > .002


def replay(ticks, *, translate=lambda key, message: message, start_s=0, **options):
    """Feed recorded messages to a new client. Return what it publishes at each tick."""
    bus, out, edge = LoopbackBus(), [], None
    client = CRTKClientBridge(bus, lambda time: edge, **options)
    command = options.get("command", "servo_jp")
    for key in (command, "jaw/servo_jp"):
        bus.subscribe(f"/PSM1/{key}", bus.kinds[f"/PSM1/{key}"],
                      lambda message, key=key: out[-1].__setitem__(key, message))
    for tick in ticks:
        edge = tick.obs.visual_edge
        edge = replace(edge, timestamp=start_s + edge.timestamp,
                       capture_timestamp_s=start_s + edge.capture_timestamp_s)
        out.append({})
        for key in MEASURED:
            message = translate(key, deepcopy(tick.messages[f"/PSM1/{key}"]))
            message["header"]["stamp"]["sec"] += start_s
            bus.publish(f"/PSM1/{key}", message)
        assert client.step() is not None, client.fault
    return out


# The tooltip-offset rotation of instrument 400006 in the dVRK tool files, which also
# gives a zero offset. Our tool frame lies 6.9 mm further along the blades.
TIP = np.array([[0., -1., 0., 0.], [0., 0., 1., 0.], [-1., 0., 0., 0.], [0., 0., 0., 1.]])
FLIP = np.diag([1., -1., -1., 1.])


def as_classic_psm(key, message):
    """Rewrite a message of the simulated arm in the published dVRK conventions."""
    message["header"]["frame_id"] = "PSM1_base"
    if key == "jaw/measured_js":
        message["position"] = [2 * message["position"][0]]
        message["velocity"] = [2 * message["velocity"][0]]
        message["effort"] = [message["effort"][0] / 2]
    elif key == "measured_js":
        message["name"] = ["outer_" + name for name in message["name"]]
    else:
        cp = ros2_bridge._decode_pose(message, "PSM1_base")
        cp = FLIP @ cp @ transform((0., -.0069, 0.)) @ TIP
        message["pose"] = _pose_stamped((cp, 0.), "")["pose"]
    return message


@pytest.mark.parametrize("command", ["servo_jp", "servo_cp"])
def test_classic_psm_convention_gives_the_same_motion(wet_slip, command):
    ticks = wet_slip[0]
    ours = replay(ticks, convention=SIM_BRIDGE, command=command)
    theirs = replay(ticks, convention=CLASSIC_PSM, command=command, translate=as_classic_psm)
    for tick, a, b in zip(ticks, ours, theirs, strict=True):
        if command == "servo_jp":
            assert a == tick.sent
            assert b[command]["name"] == ["outer_" + name for name in JOINT_NAMES]
            np.testing.assert_allclose(b[command]["position"], a[command]["position"], atol=1e-9)
        else:
            poses = [ros2_bridge._decode_pose(x[command], x[command]["header"]["frame_id"])
                     for x in (a, b)]
            np.testing.assert_allclose(FLIP @ poses[1] @ TIP.T @ PADS, poses[0], atol=1e-8)
        assert b[command]["header"]["frame_id"] == "PSM1_base"
        # The full opening between the blades, not the angle of one.
        assert b["jaw/servo_jp"]["position"][0] == pytest.approx(
            2 * a["jaw/servo_jp"]["position"][0], abs=1e-12)


def test_wall_clock_stamps_give_the_same_motion(wet_slip):
    """Seconds since 1970 leave a float only 0.2 us of resolution."""
    ticks = wet_slip[0]
    late = replay(ticks, convention=SIM_BRIDGE, start_s=1_790_000_000)
    setpoints = [[row["servo_jp"]["position"] for row in rows]
                 for rows in ([tick.sent for tick in ticks], late)]
    # One tick of difference in a timer moves the tip by up to 0.4 mm.
    np.testing.assert_allclose(setpoints[1], setpoints[0], atol=4e-4)


# --- Topics, samples and faults, on synthetic measurements.

def sample(time, q=HOME, *, jaw=.24, frame="world"):
    """What the simulated arm would publish at rest in this pose."""
    q = np.asarray(q, dtype=float)
    pose = FLIP @ forward(q, PADS)
    return {"measured_js": _joint_state((q, np.zeros(6), np.zeros(6), time), JOINT_NAMES, frame),
            "jaw/measured_js": _joint_state((np.array([jaw]), np.zeros(1), np.zeros(1), time),
                                            ("jaw",), frame),
            "measured_cp": _pose_stamped((pose, time), frame)}


def seen(time, **changes):
    return replace(VisualEdgeObservation(time, np.array([0., 0., .124]), np.zeros(3), 0.,
                                         capture_timestamp_s=time), **changes)


class Rig:
    def __init__(self, **options):
        self.bus, self.sent = LoopbackBus(), []
        options.setdefault("convention", SIM_BRIDGE)
        options.setdefault("vision", seen)
        self.client = CRTKClientBridge(self.bus, options.pop("vision"), **options)
        for topic, kind in list(self.bus.kinds.items()):
            if "servo" in topic:
                self.bus.subscribe(topic, kind, lambda message, topic=topic:
                                   self.sent.append((topic, message)))

    def feed(self, messages):
        for key, message in messages.items():
            self.bus.publish(f"/PSM1/{key}", message)
        return self.client.step()


def test_topics_types_and_namespace():
    bus = LoopbackBus()
    CRTKClientBridge(bus, seen)
    assert bus.kinds == {f"/PSM1/{key}": kind for key, kind in {
        **MEASURED, "servo_jp": "JointState", "jaw/servo_jp": "JointState"}.items()}
    bus = LoopbackBus()
    client = CRTKClientBridge(bus, seen, namespace="cart/PSM2/", command="servo_cp")
    assert client.frame_id == "PSM2_base"
    assert bus.kinds == {f"/cart/PSM2/{key}": kind for key, kind in {
        **MEASURED, "servo_cp": "PoseStamped", "jaw/servo_jp": "JointState"}.items()}
    for options in ({"namespace": "/"}, {"command": "move_jp"}):
        with pytest.raises(ValueError):
            CRTKClientBridge(LoopbackBus(), seen, **options)
    with pytest.raises(TypeError):
        bus.advertise("/cart/PSM2/servo_cp", "JointState")


def test_command_messages_are_plain_ros_shaped_data():
    rig = Rig()
    assert rig.feed(sample(1.25)) is not None
    (topic, arm), (jaw_topic, jaw) = rig.sent
    assert (topic, jaw_topic) == ("/PSM1/servo_jp", "/PSM1/jaw/servo_jp")
    assert json.loads(json.dumps([arm, jaw])) == [arm, jaw]
    for message, names in ((arm, list(JOINT_NAMES)), (jaw, ["jaw"])):
        assert message["header"] == {"frame_id": "world", "stamp": {"sec": 1, "nanosec": 250000000}}
        assert message["name"] == names and len(message["position"]) == len(names)
        # A position goal only. Zeros would be a velocity and a torque goal.
        assert message["velocity"] == message["effort"] == []
    # At rest, the first setpoint is where the arm is.
    np.testing.assert_allclose(arm["position"], HOME, atol=5e-4)


def test_waits_for_a_complete_new_sample():
    rig = Rig()
    first = sample(.01)
    for key in list(MEASURED)[:2]:
        assert rig.feed({key: first[key]}) is None
    assert rig.feed({"measured_cp": first["measured_cp"]}) is not None
    # The same sample again, then the joints of the next cycle with the old pose.
    assert rig.feed(first) is None
    late = sample(.02)
    assert rig.feed({key: late[key] for key in list(MEASURED)[:2]}) is None
    assert rig.feed({"measured_cp": late["measured_cp"]}) is not None
    assert rig.client.fault is None and len(rig.sent) == 4


def edited(key, **fields):
    message = sample(.02)
    message[key].update(fields)
    return message


@pytest.mark.parametrize("message", [
    edited("measured_js", position=[0.] * 5),
    edited("measured_js", position=[0., 0., np.nan, 0., 0., 0.]),
    edited("measured_js", effort=[]),
    edited("measured_js", name=list(JOINT_NAMES[::-1])),
    edited("jaw/measured_js", velocity=[np.inf]),
    edited("measured_cp", header={"frame_id": "ECM", "stamp": {"sec": 0, "nanosec": 20000000}}),
    edited("measured_cp", pose={"position": dict(x=0., y=0., z=.1),
                                "orientation": dict(x=0., y=0., z=0., w=0.)}),
    edited("measured_js", header={}),
    sample(.5),  # half a second without data
    sample(.005),  # a clock that ran backwards
    sample(.02, HOME + [0., 0., .006, 0., 0., 0.]),  # an arm away from its setpoint
], ids=["length", "nan", "no-effort", "order", "inf", "frame", "quaternion", "stamp", "gap",
        "backwards", "lead"])
def test_faults_silence_the_client_until_an_operator_reset(message):
    rig = Rig()
    assert rig.feed(sample(.01)) is not None
    rig.sent.clear()
    assert rig.feed(message) is None and rig.client.fault
    assert rig.feed(sample(.03)) is None and not rig.sent
    moved = HOME + [0., 0., .010, 0., 0., 0.]
    rig.client.reset()
    assert rig.client.step() is None  # No setpoint from data before the reset.
    assert rig.feed(sample(.04, moved)) is not None and rig.client.fault is None
    np.testing.assert_allclose(rig.sent[0][1]["position"], moved, atol=5e-4)


def test_setpoint_that_the_arm_ignores_ends_the_run():
    """An arm that is not enabled stays put. The setpoint must not run away from it."""
    rig = Rig(controller=SimpleNamespace(operator_reset=lambda: None), estimator=StripEstimator())
    command = SimpleNamespace(ee_vel_cmd=np.array([0., 0., -.035]), jaw_pos_cmd=.24)
    rig.client.controller = type("Pull", (), {
        "operator_reset": lambda self: None, "__call__": lambda self, *args: command})()
    replies = [rig.feed(sample(.01 * k)) for k in range(1, 40)]
    assert "ahead of the arm" in rig.client.fault
    assert 10 < sum(reply is not None for reply in replies) < 20
    depth = [message["position"][2] for topic, message in rig.sent if topic == "/PSM1/servo_jp"]
    assert HOME[2] - .0056 < min(depth) < HOME[2] - .0045


def test_late_sample_bounds_the_setpoint_step():
    rig = Rig()
    command = SimpleNamespace(ee_vel_cmd=np.array([.01, 0., 0.]), jaw_pos_cmd=.24)
    rig.client.controller = lambda *args: command
    steps = [(FLIP @ forward(HOME, PADS))[0, 3]]
    for time in (.01, .02, .04, .10):
        assert rig.feed(sample(time)) is command
        steps.append((FLIP @ forward(rig.sent[-2][1]["position"], PADS))[0, 3])
    np.testing.assert_allclose(np.diff(steps), [1e-4, 1e-4, 2e-4, 2e-4], atol=1e-9)


def test_new_exposure_shares_the_sample_time_once():
    exposures = {}
    rig = Rig(vision=lambda time: exposures["edge"])
    # Unrounded simulator times against stamps in whole nanoseconds.
    for time, capture in ((.0100000000003, .0100000000003), (.02, .0100000000003),
                          (.03, .0294), (.04, .0294), (.05, .0294)):
        exposures["edge"] = seen(time, capture_timestamp_s=capture)
        assert rig.feed(sample(time)) is not None
        exposures.setdefault("labels", []).append(
            rig.client.observation.visual_edge.capture_timestamp_s)
    assert exposures["labels"] == [.01, .01, .03, .03, .03]
    # An exposure from an earlier cycle keeps its time, so it is no evidence of slip.
    exposures["edge"] = seen(.06, capture_timestamp_s=.042)
    rig.feed(sample(.06))
    assert rig.client.observation.visual_edge.capture_timestamp_s == .042


def test_frozen_camera_counts_as_dark():
    rig = Rig(vision=lambda time: seen(.01))
    dark = []
    for k in range(1, 14):
        assert rig.feed(sample(.01 * k)) is not None
        dark.append(rig.client.observation.visual_edge.occluded)
    assert dark == [False] * 11 + [True] * 2


# --- The node, on stand-ins for ROS 2.

def test_imports_without_ros_or_mujoco():
    code = """
import sys
sys.modules["rclpy"] = None
from dvrk_tissue_recovery import ros2
assert "mujoco" not in sys.modules and "matplotlib" not in sys.modules
bus = ros2.LoopbackBus()
ros2.CRTKClientBridge(bus, None)
assert len(bus.kinds) == 5 and "mujoco" not in sys.modules
try:
    ros2.CRTKRecoveryNode(None)
except ImportError as error:
    assert "rclpy" in str(error)
else:
    raise AssertionError("Built a node without ROS")
"""
    subprocess.run([sys.executable, "-c", code], check=True, env={
        "PYTHONPATH": str(ros2.__path__[0]) + "/../..", "PATH": ""})


class Message:
    """Checks field names and types the way generated ROS 2 Python messages do."""

    fields = {}

    def __init__(self):
        for name, kind in self.fields.items():
            object.__setattr__(self, name, kind())

    def __setattr__(self, name, value):
        kind = self.fields[name]
        if kind is FloatArray:
            assert isinstance(value, (list, tuple, array)) and all(type(x) is float for x in value)
            value = array("d", value)
        elif kind is list:
            assert all(type(x) is str for x in value)
        else:
            assert type(value) is kind, (name, value)
        object.__setattr__(self, name, value)


def message_type(type_name, /, **fields):
    return type(type_name, (Message,), {"fields": fields})


class FloatArray(array):
    def __new__(cls):
        return array("d")


Time = message_type("Time", sec=int, nanosec=int)
Header = message_type("Header", stamp=Time, frame_id=str)
JointState = message_type("JointState", header=Header, name=list, position=FloatArray,
                          velocity=FloatArray, effort=FloatArray)
Point = message_type("Point", x=float, y=float, z=float)
Quaternion = message_type("Quaternion", x=float, y=float, z=float, w=float)
Pose = message_type("Pose", position=Point, orientation=Quaternion)
PoseStamped = message_type("PoseStamped", header=Header, pose=Pose)
OperatingState = message_type("OperatingState", header=Header, state=str, is_homed=bool, is_busy=bool)
StringStamped = message_type("StringStamped", header=Header, string=str)


class Node:
    """The part of rclpy.node.Node in use, with some attributes a subclass must not touch."""

    graph = defaultdict(list)
    kinds = {}

    def __init__(self, node_name):
        self.name, self.errors = node_name, []
        self._publishers, self._subscriptions, self._timers = [], [], []

    def _endpoint(self, kind, topic, depth):
        assert self.kinds.setdefault(topic, kind) is kind, topic
        assert topic.startswith("/") and depth

    def create_publisher(self, msg_type, topic, qos_profile):
        self._endpoint(msg_type, topic, qos_profile)

        def publish(message):
            assert type(message) is msg_type
            for callback in self.graph[topic]:
                callback(message)

        self._publishers.append(topic)
        return SimpleNamespace(publish=publish)

    def create_subscription(self, msg_type, topic, callback, qos_profile):
        self._endpoint(msg_type, topic, qos_profile)
        self.graph[topic].append(callback)
        self._subscriptions.append(topic)

    def create_timer(self, timer_period_sec, callback):
        self._timers.append((timer_period_sec, callback))
        return SimpleNamespace(period=timer_period_sec)

    def get_logger(self):
        return SimpleNamespace(error=self.errors.append, warning=self.errors.append)


@pytest.fixture
def ros(monkeypatch):
    """The module as it would import on a machine with ROS 2."""
    monkeypatch.setattr(Node, "graph", defaultdict(list))
    monkeypatch.setattr(Node, "kinds", {})
    for name, contents in {
        "rclpy": {}, "rclpy.node": {"Node": Node},
        "sensor_msgs": {}, "sensor_msgs.msg": {"JointState": JointState},
        "geometry_msgs": {}, "geometry_msgs.msg": {"PoseStamped": PoseStamped},
    }.items():
        module = ModuleType(name)
        module.__dict__.update(contents)
        monkeypatch.setitem(sys.modules, name, module)
    name = crtk_node.__name__
    monkeypatch.setattr(ros2, "crtk_node", crtk_node)  # restored with sys.modules
    monkeypatch.delitem(sys.modules, name)
    yield import_module(name)
    monkeypatch.undo()
    assert sys.modules[name] is crtk_node


def fill(kind, payload):
    return ros2_bridge._fill(kind(), payload)


def test_node_sends_the_recorded_commands(ros, wet_slip):
    ticks = wet_slip[0]
    edge = None
    node = ros.CRTKRecoveryNode(lambda time: edge, convention=ros.SIM_BRIDGE)
    assert isinstance(node, Node) and node.name == "psm_tissue_recovery"
    assert node._publishers == ["/PSM1/servo_jp", "/PSM1/jaw/servo_jp"]
    assert node._subscriptions == [f"/PSM1/{key}" for key in MEASURED]
    (period, tick_callback), = node._timers
    assert period == .01
    sent = []
    for key in ("servo_jp", "jaw/servo_jp"):
        node.create_subscription(JointState, f"/PSM1/{key}", sent.append, 1)
    for tick in ticks:
        edge = tick.obs.visual_edge
        for key, kind in MEASURED.items():
            topic = f"/PSM1/{key}"
            for callback in Node.graph[topic]:
                callback(fill({"JointState": JointState, "PoseStamped": PoseStamped}[kind],
                              tick.messages[topic]))
        tick_callback()
        for message, expected in zip(sent, tick.sent.values(), strict=True):
            assert message.position.tolist() == expected["position"]
            assert message.name == expected["name"]
            assert message.header.stamp.nanosec == expected["header"]["stamp"]["nanosec"]
            assert not message.velocity and not message.effort
        sent.clear()
    assert not node.errors


def test_node_reports_a_fault_once(ros):
    node = ros.CRTKRecoveryNode(seen, convention=ros.SIM_BRIDGE, node_name="recovery")
    message = fill(JointState, sample(.01)["measured_js"])
    message.effort = []
    for callback in Node.graph["/PSM1/measured_js"]:
        callback(message)
    for _ in range(3):
        node._timers[0][1]()
    assert len(node.errors) == 1 and "invalid measured_js" in node.errors[0]


@pytest.mark.parametrize("command", ["servo_jp", "servo_cp"])
def test_node_and_simulated_arm_agree_on_topics_and_types(ros, monkeypatch, command):
    kinds = {kind.__name__: kind for kind in (JointState, PoseStamped, OperatingState, StringStamped)}
    monkeypatch.setattr(ros2_bridge, "_ros_types", lambda: (kinds, 10))
    env = DVRKTissueEnv()
    try:
        obs = env.reset()
        env.arm.hold()
        server, arm_node = ROS2Bridge(env.arm), Node("arm")
        assert server.attach(arm_node)
        node = ros.CRTKRecoveryNode(lambda time: obs.visual_edge, convention=ros.SIM_BRIDGE,
                                    command=command)
        for _ in range(5):
            server.publish()
            node.control_tick()
            # The reference closes the jaw from the first tick.
            assert env.arm.jaw.setpoint_js()[0][0] == pytest.approx(
                np.clip(.038 + 1.6 * (obs.jaw_pos - .16), .038, .24))
            obs = env.step()
        assert node.client.observation.timestamp == pytest.approx(.04)
        assert not node.errors and not arm_node.errors
    finally:
        env.close()


def test_conventions_match_their_sources():
    assert SIM_BRIDGE.jaw_ratio == 1. and CLASSIC_PSM.jaw_ratio == 2.
    np.testing.assert_allclose(CLASSIC_PSM.tip, TIP, atol=1e-15)
    np.testing.assert_allclose(CLASSIC_PSM.world, FLIP, atol=1e-15)
    np.testing.assert_allclose(Rotation.from_matrix(CLASSIC_PSM.world[:3, :3]).magnitude(), pi)
