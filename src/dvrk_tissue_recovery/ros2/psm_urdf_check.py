"""Audit our MuJoCo Classic PSM against the official URDF, one parameter at a time.

    python -m dvrk_tissue_recovery.ros2.psm_urdf_check
    python -m dvrk_tissue_recovery.ros2.psm_urdf_check --urdf-root path/to/dvrk_model

The simulated values come from the compiled models, so a default or an include in
the XML cannot hide a change. The official ones are recorded in `psm_kinematics`.
`--urdf-root` also compares that record with the xacro files of a dvrk_model clone.

This compares two models. It says nothing about any physical arm. Each mismatch has
an entry in `DISCREPANCIES`. The exit status is 1 if a mismatch has none, or if an
entry no longer has a mismatch.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from math import inf
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .psm_kinematics import (
    ARM_JOINTS, INSTRUMENT, LIMITS, REVISION, SHAFT_LENGTH_M, SHAFT_RADIUS_M, URDF_EFFORT,
    URDF_JOINTS, URDF_VELOCITY, UrdfJoint, forward, transform,
)

# Our quaternions carry six digits, hence microradians and, at arm's length, less
# than a micrometre. Lengths and joint limits are copied and must agree exactly.
EXACT = 1e-9
ANGLE_TOL_RAD = 2e-6
FK_TOL_M = 1e-6
FK_SAMPLES = 2000

DISCREPANCIES = {
    "jaw.drives": (
        "The URDF drives one virtual jaw joint and both blades mimic it at +0.5 and -0.5. "
        "We drive the two hinges separately with mirrored targets, so they can deflect "
        "unequally under load. Our jaw angle is that of one blade, half the URDF jaw angle."),
    "jaw_1.closed_limit": (
        "The URDF jaw closes to -20 deg, which is -10 deg per blade, so that position error "
        "squeezes the tissue. Our hinges stop at 0, where the blades meet."),
    "jaw_2.closed_limit": "As for jaw_1, mirrored.",
    "tool.position": (
        "The URDF tool tip lies on the wrist yaw axis. Our tool frame lies 6.9 mm further "
        "along the blades, at the center of the contact pads."),
    "tool.orientation": (
        "The URDF tool tip is rotated by rpy (0, 90, 90) deg from the wrist yaw link. Our "
        "tool frame keeps the axes of that link."),
    "base.orientation": (
        "The URDF places the RCM frame upright at the world origin. Our scene mounts the arm "
        "upside down, turned by 180 deg about X, so world +Z is the direction of insertion."),
    "base.mount_joint": (
        "Our scene adds a prescribed lateral slide under the RCM to simulate trocar motion. "
        "The URDF base is fixed."),
    "limits.velocity": (
        "The URDF gives every joint 0.4 rad/s or m/s. Our model has no joint speed limit. The "
        "controller limits the speed of the tool instead."),
    "limits.effort": (
        "The URDF gives every joint 1000 N or Nm, a placeholder. Our force caps are our own "
        "choice and are not official values."),
    "dynamics.inertials": (
        "The URDF has no inertial data. Our masses and inertias are estimates from the "
        "geometry, and the damping, armature and servo gains are our own choice."),
}


@dataclass(frozen=True)
class Check:
    name: str
    official: str
    simulated: str
    error: float  # inf if two values that cannot be subtracted differ
    tolerance: float = 0.
    unit: str = ""

    @property
    def matches(self) -> bool:
        return self.error <= self.tolerance

    @property
    def documented(self) -> bool:
        """A match without an entry, or a mismatch with one."""
        return self.matches != (self.name in DISCREPANCIES)


def _number(value) -> str:
    return " ".join(f"{x:.6g}" for x in np.round(np.atleast_1d(value), 9) + 0.)


def _close(name, official, simulated, tolerance, unit) -> Check:
    error = float(np.max(np.abs(np.subtract(official, simulated))))
    return Check(name, _number(official), _number(simulated), error, tolerance, unit)


def _same(name, official, simulated) -> Check:
    return Check(name, str(official), str(simulated), 0. if official == simulated else inf)


def _pose(rotation, position=(0., 0., 0.)) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = np.reshape(rotation, (3, 3)), position
    return pose


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    return float(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude())


def _turned(name, official, simulated, tolerance=ANGLE_TOL_RAD) -> Check:
    rpy = (_number(np.rad2deg(Rotation.from_matrix(pose[:3, :3]).as_rotvec()))
           for pose in (official, simulated))
    return Check(name, *(f"rotvec {value} deg" for value in rpy),
                 _angle(official, simulated), tolerance, "rad")


def _joints(m, mj):
    """Type, parent, axis, origin, limits and coupling of every moving joint."""
    kinds = {"revolute": "hinge", "continuous": "hinge", "prismatic": "slide"}
    names = {int(mj.mjtJoint.mjJNT_HINGE): "hinge", int(mj.mjtJoint.mjJNT_SLIDE): "slide"}
    couplings = {int(m.eq_obj1id[i]): (m.joint(int(m.eq_obj2id[i])).name, m.eq_data[i, :5])
                 for i in range(m.neq) if m.eq_type[i] == mj.mjtEq.mjEQ_JOINT}
    for joint in URDF_JOINTS.values():
        if joint.name in ("jaw", "tool_tip"):
            continue
        ours = m.joint(joint.name)
        body = m.body(int(ours.bodyid[0]))
        yield _same(f"{joint.name}.type", kinds[joint.kind], names[int(ours.type[0])])
        yield _same(f"{joint.name}.links", f"{joint.parent} > {joint.child}",
                    " > ".join(m.body(int(b)).name.removeprefix("PSM1_")
                               if b else "base_link" for b in (body.parentid[0], body.id)))
        yield _close(f"{joint.name}.axis", (0, 0, 1), ours.axis, EXACT, "")
        # MuJoCo measures a joint from its own anchor and reference position.
        yield _close(f"{joint.name}.zero", (0, 0, 0, 0), [*ours.pos, *ours.qpos0], EXACT, "")
        yield _close(f"{joint.name}.origin", joint.xyz, body.pos, EXACT, "m")
        yield _turned(f"{joint.name}.orientation", transform(rpy=joint.rpy),
                      _pose(Rotation.from_quat(np.roll(body.quat, -1)).as_matrix()))
        limited = bool(m.jnt_limited[ours.id])
        if joint.name in ARM_JOINTS:
            unit = "m" if joint.kind == "prismatic" else "rad"
            yield _close(f"{joint.name}.limits", joint.limits,
                         ours.range if limited else (-inf, inf), EXACT, unit)
        elif joint.kind == "continuous":
            yield _same(f"{joint.name}.limits", "none", "limited" if limited else "none")
            master, coefficients = couplings.get(ours.id, ("none", np.zeros(5)))
            yield _same(f"{joint.name}.mimics", joint.mimic[0], master)
            yield _close(f"{joint.name}.mimic_ratio", (0, joint.mimic[1], 0, 0, 0),
                         coefficients, EXACT, "")


def _jaw(m):
    jaw = URDF_JOINTS["jaw"]
    driven = {m.joint(int(j)).name for j in m.actuator_trnid[:, 0]}
    yield _same("jaw.drives", "jaw", " ".join(sorted(n for n in driven if n.startswith("jaw"))))
    for name in ("jaw_1", "jaw_2"):
        # The blade limits are +-90 deg in the URDF. The driven joint is tighter.
        ratio = URDF_JOINTS[name].mimic[1]
        closed, opened = (ratio * limit for limit in jaw.limits)
        ours = sorted(m.joint(name).range, key=abs)
        yield _close(f"{name}.closed_limit", closed, ours[0], EXACT, "rad")
        yield _close(f"{name}.open_limit", opened, ours[1], EXACT, "rad")


def _assembled(m, mj):
    """Whole-arm geometry over the full joint range, not only at zero."""
    data = mj.MjData(m)
    wrist, roll = m.body("PSM1_wrist_yaw_link").id, m.joint("roll").id
    adr = [int(m.joint(name).qposadr[0]) for name in ARM_JOINTS]
    offset = angle = rcm = 0.
    for q in np.random.default_rng(0).uniform(*LIMITS.T, (FK_SAMPLES, 6)):
        data.qpos[adr] = q
        mj.mj_kinematics(m, data)
        ours, official = _pose(data.xmat[wrist], data.xpos[wrist]), forward(q)
        offset = max(offset, float(np.linalg.norm(ours[:3, 3] - official[:3, 3])))
        angle = max(angle, _angle(official, ours))
        # The shaft must pass through the remote center, our world origin.
        rcm = max(rcm, float(np.linalg.norm(np.cross(data.xanchor[roll], data.xaxis[roll]))))
    yield Check("fk.position", f"{FK_SAMPLES} poses", "worst case", offset, FK_TOL_M, "m")
    yield Check("fk.orientation", f"{FK_SAMPLES} poses", "worst case", angle, ANGLE_TOL_RAD, "rad")
    yield _close("rcm.shaft_offset", 0, rcm, FK_TOL_M, "m")
    shaft = next(g for g in map(m.geom, range(m.ngeom))
                 if g.type[0] == mj.mjtGeom.mjGEOM_CYLINDER
                 and m.body(int(g.bodyid[0])).name == "PSM1_roll_link")
    yield _close("shaft.radius", SHAFT_RADIUS_M, shaft.size[0], EXACT, "m")
    yield _close("shaft.length", SHAFT_LENGTH_M, 2 * shaft.size[1], EXACT, "m")


def _scene(scene, mj):
    """The mounting and the tool frame of the assembled benchmark scene."""
    from ..sim.kinematics import tool_pose

    data = mj.MjData(scene)
    mj.mj_kinematics(scene, data)
    wrist = scene.body("arm/PSM1_wrist_yaw_link").id
    tool = np.linalg.solve(_pose(data.xmat[wrist], data.xpos[wrist]), tool_pose(scene, data))
    tip = transform(URDF_JOINTS["tool_tip"].xyz, URDF_JOINTS["tool_tip"].rpy)
    yield _close("tool.position", tip[:3, 3], tool[:3, 3], EXACT, "m")
    yield _turned("tool.orientation", tip, tool)
    base = body = scene.body("arm/PSM1_base_link").id
    yield _close("base.position", (0, 0, 0), data.xpos[base], EXACT, "m")
    yield _turned("base.orientation", np.eye(4), _pose(data.xmat[base]))
    mount = []
    while body:  # up to the world
        mount += [scene.joint(j).name for j in np.flatnonzero(scene.jnt_bodyid == body)]
        body = int(scene.body_parentid[body])
    yield _same("base.mount_joint", "none", " ".join(mount) or "none")
    # The scene attaches a copy of the arm. Check that nothing changed on the way.
    for name in ARM_JOINTS:
        attached = scene.joint(f"arm/{name}")
        yield _close(f"scene.{name}", [*URDF_JOINTS[name].limits, *URDF_JOINTS[name].xyz],
                     [*attached.range, *scene.body(int(attached.bodyid[0])).pos], EXACT, "")


def _unmodelled(m):
    """What the URDF leaves open or fills with placeholders."""
    yield _same("limits.velocity", f"{URDF_VELOCITY:g}", "none")
    caps = m.actuator_forcerange[:, 1]
    yield _close("limits.effort", np.full(len(caps), URDF_EFFORT), caps, EXACT, "N or Nm")
    yield _same("dynamics.inertials", "none", f"{m.body_mass.sum():.3f} kg over {m.nbody - 1} links")


def audit(model=None, scene=None) -> list[Check]:
    """Compare the packaged models, or the given ones, with the recorded URDF."""
    import mujoco as mj

    from ..assets import PSM_CLASSIC, SCENE

    m = mj.MjModel.from_xml_path(str(PSM_CLASSIC)) if model is None else model
    scene = mj.MjModel.from_xml_path(str(SCENE)) if scene is None else scene
    return [*_joints(m, mj), *_jaw(m), *_assembled(m, mj), *_scene(scene, mj), *_unmodelled(m)]


def _values(text: str) -> tuple[float, ...]:
    """Numbers of a xacro attribute, whose only expressions are ${PI_2} and -${PI_2}."""
    return tuple(map(float, text.replace("${PI_2}", repr(np.pi / 2)).split()))


def read_urdf(root: Path) -> dict[str, UrdfJoint]:
    """Parse the recorded joints from a dvrk_model clone, without ROS or xacro."""
    joints = {}
    for source in dict.fromkeys(joint.source for joint in URDF_JOINTS.values()):
        for node in ET.parse(Path(root) / source).iter("joint"):
            if node.get("name") not in URDF_JOINTS:
                continue
            axis, limit, mimic = (node.find(tag) for tag in ("axis", "limit", "mimic"))
            if axis is not None and _values(axis.get("xyz")) != (0., 0., 1.):
                raise ValueError(f"Expected {node.get('name')} to turn or slide along Z")
            if limit is not None and _values(f"{limit.get('velocity')} {limit.get('effort')}") != (
                    URDF_VELOCITY, URDF_EFFORT):
                raise ValueError(f"Unexpected speed or effort limit on {node.get('name')}")
            parent, child = (node.find(tag).get("link").removeprefix("${prefix}")
                             for tag in ("parent", "child"))
            origin = node.find("origin")
            joints[node.get("name")] = UrdfJoint(
                node.get("name"), node.get("type"), parent, child,
                _values(origin.get("xyz")), _values(origin.get("rpy")), source,
                None if limit is None else _values(f"{limit.get('lower')} {limit.get('upper')}"),
                None if mimic is None else (mimic.get("joint"), float(mimic.get("multiplier"))))
    return joints


def read_instrument(root: Path) -> dict[str, str]:
    """The parts of the default instrument, from the flat YAML table."""
    entry = re.search(rf"'{INSTRUMENT}':\n((?:    .+\n)+)", (
        Path(root) / "urdf/common/instruments/instruments.yaml").read_text())
    if entry is None:
        raise ValueError(f"No instrument {INSTRUMENT}")
    return {key.strip(): value.strip(" '") for key, value in
            (line.split(":", 1) for line in entry[1].splitlines())}


def stale_records(root: Path) -> list[str]:
    """Names of the recorded joints and parts that differ from the clone at `root`."""
    found = read_urdf(root)
    stale = [name for name, joint in URDF_JOINTS.items() if found.get(name) != joint]
    parts = read_instrument(root)
    sources = {joint.source for joint in URDF_JOINTS.values()}
    stale += [f"instrument {part}" for part in ("roll", "wrist_pitch", "wrist_yaw", "tip")
              if f"urdf/common/instruments/{part}/{part}_{parts[part]}.urdf.xacro" not in sources]
    return stale


def report(checks: list[Check]) -> str:
    lines = [f"Classic PSM1 with instrument {INSTRUMENT}, jhu-dvrk/dvrk_model {REVISION[:7]}",
             f"{'':9} {'parameter':24} {'official':>38} {'simulated':>38} {'error':>9} {'tol':>8} unit"]
    for c in checks:
        status = "ok" if c.matches else "DIFFERS" if c.documented else "UNKNOWN"
        lines.append(f"{status:9} {c.name:24} {c.official:>38} {c.simulated:>38} "
                     f"{c.error:9.2g} {c.tolerance:8.1g} {c.unit}".rstrip())
    differing = [c.name for c in checks if not c.matches]
    lines.append(f"\n{len(checks) - len(differing)} of {len(checks)} parameters match. "
                 f"{len(differing)} differ:")
    lines += [f"- {name}: {DISCREPANCIES.get(name, 'NOT DOCUMENTED')}" for name in differing]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--urdf-root", type=Path,
                        help="Also compare the recorded values with this dvrk_model clone")
    args = parser.parse_args(argv)
    checks = audit()
    print(report(checks))
    unexplained = [c.name for c in checks if not c.documented]
    if unexplained:
        print(f"\nWrong or missing entries in DISCREPANCIES: {', '.join(unexplained)}")
    stale = [] if args.urdf_root is None else stale_records(args.urdf_root)
    if stale:
        print(f"\nThe record differs from {args.urdf_root}: {', '.join(stale)}")
    elif args.urdf_root is not None:
        print(f"\nThe record equals the xacro files in {args.urdf_root}")
    return int(bool(unexplained or stale))


if __name__ == "__main__":
    sys.exit(main())
