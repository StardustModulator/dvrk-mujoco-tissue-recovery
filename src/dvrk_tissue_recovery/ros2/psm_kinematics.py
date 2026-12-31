"""The Classic PSM chain recorded from the official URDF, with FK, Jacobian and IK.

Every number in the tables is copied from jhu-dvrk/dvrk_model at `REVISION`, for
PSM1 with its default instrument 400006 (Large Needle Driver). Nothing comes from
our MuJoCo model, so `psm_urdf_check` can compare the two. NumPy and SciPy only,
because the CRTK client needs the same chain on a machine without MuJoCo.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import pi

import numpy as np
from scipy.spatial.transform import Rotation

REVISION = "85543781b1420c6e2618087c6cec9ac50ae75e49"
INSTRUMENT = "400006"
_BASE = "urdf/Classic/PSM_base.urdf.xacro"
_PARTS = "urdf/common/instruments/"
_PI_2 = pi / 2  # ${PI_2} in the xacro. Upstream writes 1.5708 for yaw and pitch.


@dataclass(frozen=True)
class UrdfJoint:
    """One <joint>. Links omit the arm prefix, and every axis is local Z."""

    name: str
    kind: str
    parent: str
    child: str
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    source: str
    limits: tuple[float, float] | None = None
    mimic: tuple[str, float] | None = None


URDF_JOINTS = {joint.name: joint for joint in (
    UrdfJoint("yaw", "revolute", "base_link", "yaw_link", (0., 0., 0.), (0., -1.5708, 1.5708),
              _BASE, (-1.5707, 1.5707)),
    UrdfJoint("pitch", "revolute", "yaw_link", "pitch_link", (0., 0., 0.), (-1.5708, -1.5708, 0.),
              _BASE, (-.7854, .7854)),
    UrdfJoint("insertion", "prismatic", "pitch_link", "adaptor_link", (0., .4318, 0.), (_PI_2, 0., 0.),
              _BASE, (0., .240)),
    UrdfJoint("roll", "revolute", "adaptor_link", "roll_link", (0., 0., .4162), (0., 0., 0.),
              _PARTS + "roll/roll_4162.urdf.xacro", (-4.53786, 4.53786)),
    UrdfJoint("wrist_pitch", "revolute", "roll_link", "wrist_pitch_link", (0., 0., 0.),
              (-_PI_2, -_PI_2, 0.), _PARTS + "wrist_pitch/wrist_pitch_0091.urdf.xacro",
              (-1.39626, 1.39626)),
    UrdfJoint("wrist_yaw", "revolute", "wrist_pitch_link", "wrist_yaw_link", (.0091, 0., 0.),
              (-_PI_2, -_PI_2, 0.), _PARTS + "wrist_yaw/wrist_yaw_0091.urdf.xacro",
              (-1.39626, 1.39626)),
    # The driven jaw joint moves a massless link. Its angle is the full opening
    # between the blades, each of which turns by half of it.
    UrdfJoint("jaw", "revolute", "wrist_yaw_link", "jaw_link", (0., 0., 0.), (0., 0., 0.),
              _PARTS + "tip/tip_006.urdf.xacro", (-.349066, 1.39626)),
    UrdfJoint("jaw_1", "revolute", "wrist_yaw_link", "jaw_1_link", (0., 0., 0.), (0., 0., 0.),
              _PARTS + "tip/tip_006.urdf.xacro", (-1.5707, 1.5707), ("jaw", .5)),
    UrdfJoint("jaw_2", "revolute", "wrist_yaw_link", "jaw_2_link", (0., 0., 0.), (0., 0., 0.),
              _PARTS + "tip/tip_006.urdf.xacro", (-1.5707, 1.5707), ("jaw", -.5)),
    UrdfJoint("tool_tip", "fixed", "wrist_yaw_link", "tool_tip_link", (0., 0., 0.),
              (0., _PI_2, _PI_2), _PARTS + "tip/tip_006.urdf.xacro"),
    # The passive parallelogram that carries the cannula.
    UrdfJoint("pitch_2", "continuous", "yaw_link", "pitch_2_link", (0., 0., .516),
              (-_PI_2, -.29073, 0.), _BASE, mimic=("pitch", 1.)),
    UrdfJoint("pitch_3", "continuous", "yaw_link", "pitch_3_link", (0., 0., .420),
              (-_PI_2, -.29073, 0.), _BASE, mimic=("pitch", 1.)),
    UrdfJoint("pitch_4", "continuous", "pitch_2_link", "pitch_4_link", (.15, 0., 0.),
              (0., 0., 1.8615), _BASE, mimic=("pitch", -1.)),
    UrdfJoint("pitch_5", "continuous", "pitch_2_link", "pitch_5_link", (.18366, .014121, 0.),
              (0., 0., 1.8615), _BASE, mimic=("pitch", -1.)),
    UrdfJoint("pitch_6", "continuous", "pitch_4_link", "insertion_link", (.516, 0., 0.),
              (0., 0., 0.), _BASE, mimic=("pitch", 1.)),
)}
# <limit velocity effort>, the same on all driven joints whatever their size.
URDF_VELOCITY, URDF_EFFORT = .4, 1000.
# The visible shaft of roll_4162.
SHAFT_RADIUS_M, SHAFT_LENGTH_M = .0042, .3668

ARM_JOINTS = ("yaw", "pitch", "insertion", "roll", "wrist_pitch", "wrist_yaw")
LIMITS = np.array([URDF_JOINTS[name].limits for name in ARM_JOINTS])


def transform(xyz=(0., 0., 0.), rpy=(0., 0., 0.)) -> np.ndarray:
    """A URDF <origin>: fixed-axis roll, pitch and yaw, then the translation."""
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    pose[:3, 3] = xyz
    return pose


_ORIGINS = tuple(transform(URDF_JOINTS[name].xyz, URDF_JOINTS[name].rpy) for name in ARM_JOINTS)
_PRISMATIC = tuple(URDF_JOINTS[name].kind == "prismatic" for name in ARM_JOINTS)


def _chain(q) -> list[np.ndarray]:
    """Link frames after each arm joint, in the RCM frame."""
    pose, frames = np.eye(4), []
    for origin, slides, value in zip(_ORIGINS, _PRISMATIC, q, strict=True):
        motion = np.eye(4)
        if slides:
            motion[2, 3] = value
        else:
            c, s = np.cos(value), np.sin(value)
            motion[:2, :2] = [[c, -s], [s, c]]
        pose = pose @ origin @ motion
        frames.append(pose)
    return frames


def forward(q, tool: np.ndarray = np.eye(4)) -> np.ndarray:
    """Pose in the RCM frame of `tool`, a frame fixed to wrist_yaw_link."""
    return _chain(q)[-1] @ tool


def jacobian(q, tool: np.ndarray = np.eye(4)) -> np.ndarray:
    """Linear then angular velocity of the tool in the RCM frame, per joint rate."""
    frames = _chain(q)
    tip = (frames[-1] @ tool)[:3, 3]
    columns = []
    for frame, slides in zip(frames, _PRISMATIC):
        axis = frame[:3, 2]
        columns.append(np.r_[axis, 0., 0., 0.] if slides
                       else np.r_[np.cross(axis, tip - frame[:3, 3]), axis])
    return np.column_stack(columns)


def inverse(goal: np.ndarray, q, tool: np.ndarray = np.eye(4)) -> np.ndarray:
    """Newton steps from `q`, clipped to the URDF limits, as in the simulator."""
    q = np.array(q, dtype=float)
    for _ in range(30):
        pose = forward(q, tool)
        turn = Rotation.from_matrix(goal[:3, :3] @ pose[:3, :3].T).as_rotvec()
        error = np.r_[goal[:3, 3] - pose[:3, 3], turn]
        if np.linalg.norm(error) < 1e-10:
            break
        q = np.clip(q + np.linalg.lstsq(jacobian(q, tool), error, rcond=1e-5)[0], *LIMITS.T)
    return q
