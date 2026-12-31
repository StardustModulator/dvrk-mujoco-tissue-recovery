# CRTK client and Classic PSM audit

`dvrk_tissue_recovery.ros2` runs the frozen v5 controller as a CRTK client, and compares our MuJoCo arm with the official Classic PSM URDF. It was added after the `v5.0-frozen` tag and changes no benchmark code or result.

## What was tested, and what was not

ROS 2 and the dVRK stack are not installed on the development machine. No part of this has run on a ROS graph, with a dVRK console or on an arm.

| Part | Evidence |
|---|---|
| Message adapter and client logic | Closed loop with the simulated arm over an in-process bus, beside the benchmark's own loop on the same plant |
| `CRTKRecoveryNode` | Stand-ins for `rclpy` and the message classes only |
| `CLASSIC_PSM` convention | Recorded simulator messages, rewritten by hand into the published dVRK conventions |
| Kinematics | Our compiled MuJoCo models against values recorded from the URDF |

In the loopback tests every regime, recovery action and retry equals that of the benchmark loop when both use the time in the messages. These tests cover a wet slip with a regrasp and recovery, and trocar drift with a blackout that ends in the latched stop.

Message stamps have a resolution of 1 ns, while the simulator's clock adds up rounding errors. A timer that ends exactly on a tick can therefore end 10 ms earlier than in the benchmark. In the wet slip test this happens once, at the end of the 0.64 s regrasp.

## Topics

The namespace defaults to `/PSM1`.

| Direction | Topic | Type |
|---|---|---|
| in | `measured_js` | `sensor_msgs/JointState`, 6 joints |
| in | `jaw/measured_js` | `sensor_msgs/JointState` |
| in | `measured_cp` | `geometry_msgs/PoseStamped` |
| out | `servo_jp` (default) or `servo_cp` | `sensor_msgs/JointState` or `geometry_msgs/PoseStamped` |
| out | `jaw/servo_jp` | `sensor_msgs/JointState` |

```python
import rclpy
from dvrk_tissue_recovery.ros2 import CRTKRecoveryNode

rclpy.init()
rclpy.spin(CRTKRecoveryNode(vision, namespace="/PSM1"))
```

CRTK has no topic for the endoscope. `vision(time)` must return a `VisualEdgeObservation` for that time. `RGBEdgeTracker.sample` has this form, once something feeds its `update` with calibrated images.

Without ROS, connect `CRTKClientBridge` to a `LoopbackBus`, as `tests/test_ros2_crtk.py` does.

The client goes silent, and the arm keeps its last setpoint, after an invalid message, a wrong frame, a gap of more than 0.1 s, or a setpoint more than 5 mm ahead of the arm. Only `reset()` ends this. It does not subscribe to `operating_state` and never powers, homes or enables an arm.

## Conventions

| | `SIM_BRIDGE` (`crtk.ROS2Bridge`) | `CLASSIC_PSM` (default) |
|---|---|---|
| Jaw angle | One blade | Full opening, twice as large |
| Jaw torque | Conjugate to one blade angle | Half as large |
| `measured_cp` | Center of the contact pads | Wrist yaw axis, axes turned by rpy (0, 90, 90)° |
| Reference frame | `world`, +Z along insertion | `PSM1_base`, upright |

Our own `ROS2Bridge` therefore does not use the jaw angle of the URDF. A client written for a dVRK would open and close the simulated jaw by the wrong amount.

## Comparison with the official URDF

The reference is PSM1 with instrument 400006 in [jhu-dvrk/dvrk_model](https://github.com/jhu-dvrk/dvrk_model) at `8554378`.

```
python -m dvrk_tissue_recovery.ros2.psm_urdf_check --urdf-root path/to/dvrk_model
```

**The arm kinematics match.** Joint types, axes, link order, origins and limits agree for all six arm joints, as do the parallelogram and its mimic ratios. This includes the 431.8 mm offset of the insertion joint, the 416.2 mm shaft and the 9.1 mm wrist. Over 2,000 random poses the wrist differs by at most 0.2 µm and 0.9 µrad, which is rounding in our quaternions. The shaft axis passes through the remote center.

This is agreement by construction, since our XML was converted from the same URDF. It rules out conversion errors and later edits. It is not independent evidence about a physical arm.

**These parameters differ:**

| Parameter | URDF | Ours |
|---|---|---|
| Jaw drive | One virtual joint, blades mimic it at ±0.5 | Two separate hinges with mirrored targets |
| Closed jaw | −20°, or −10° per blade | 0° per blade |
| Tool frame | On the wrist yaw axis, turned by rpy (0, 90, 90)° | 6.9 mm further, at the pads, not turned |
| Base | Upright and fixed | Upside down, on a lateral slide that simulates trocar motion |
| Speed limits | 0.4 for every joint | None on the joints |
| Effort limits | 1000 for every joint, a placeholder | Our own force caps |
| Inertia, damping | None | Our own estimates |

The closed jaw matters most for a transfer. A dVRK squeezes by commanding an angle below zero, and our model cannot do that.

## Before any use on an arm

- **Friction:** the v5 calibration was fitted to the simulated insertion axis. Fit it again from free-space sweeps of the arm.
- **Jaw effort:** the grasp thresholds of the estimator are torques of the simulated jaw.
- **Camera delay:** the benchmark had no delay between exposure and control. The estimator takes slip and yield evidence only from an exposure less than 10 ms old, so with a slower camera it would have to rely on effort alone.
- **Scene:** the vessel, the tissue and the pull direction are fixed in the frame of the remote center. The client does not register them.
