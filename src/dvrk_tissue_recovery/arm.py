"""Classic PSM structure, collision and full-travel mechanical checks."""
from itertools import product
from pathlib import Path

import mujoco as mj
import numpy as np

from .assets import PSM_CLASSIC as PSM

ROOT = Path(__file__).resolve().parents[2]
DRIVES = ("yaw", "pitch", "insertion", "roll", "wrist_pitch", "wrist_yaw", "jaw_1", "jaw_2")
MIMICS = ("pitch_2", "pitch_4", "pitch_6", "pitch_5", "pitch_3")
RATIOS = np.array([1, -1, 1, -1, 1])
LIMITS = np.array([3, 3, 15, .12, .08, .08, .032, .032])
# Broad sanity windows in grams, including the virtual pitch frame.
MASS_G = dict(yaw=(200, 700), pitch=(.1, 5), adaptor=(80, 350), roll=(10, 80),
              wrist_pitch=(.2, 5), wrist_yaw=(.1, 3), jaw_1=(.05, 1), jaw_2=(.05, 1),
              pitch_2=(100, 500), pitch_3=(10, 100), pitch_4=(50, 300),
              pitch_5=(15, 200), insertion=(200, 850))


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def equality_counts(m):
    """Count constraints in the compiled model, including inactive ones."""
    welds = int(np.count_nonzero(m.eq_type == mj.mjtEq.mjEQ_WELD))
    connects = int(np.count_nonzero(m.eq_type == mj.mjtEq.mjEQ_CONNECT))
    joints = m.eq_type == mj.mjtEq.mjEQ_JOINT
    mimics = sum(m.joint(int(a)).name.split("/")[-1] in MIMICS
                 and m.joint(int(b)).name.split("/")[-1] == "pitch"
                 for a, b in zip(m.eq_obj1id[joints], m.eq_obj2id[joints]) if b >= 0)
    return dict(neq=m.neq, mimics=mimics, neq_grasp=welds + connects,
                welds=welds, connects=connects)


def check_structure(m):
    prefix = "arm/" if m.nflex else ""
    offset = m.joint(prefix + "yaw").id
    names = [m.joint(offset + i).name for i in range(13)]
    require(names == [prefix + name for name in DRIVES + MIMICS] and m.nu == 8 and
            np.array_equal(m.actuator_trnid[:, 0], offset + np.arange(8)), "Unexpected joint order or drive")
    eq = equality_counts(m)
    require(eq["neq"] == eq["mimics"] == 5 and eq["neq_grasp"] == 0
            and np.all(m.eq_active0) and np.array_equal(m.eq_obj1id - offset, [8, 12, 9, 11, 10])
            and np.all(m.eq_obj2id == offset + 1)
            and np.array_equal(m.eq_data[:, 1], RATIOS[m.eq_obj1id - offset - 8])
            and not m.eq_data[:, [0, 2, 3, 4]].any(), "Expected only the five pitch mimics")
    require(np.all(m.actuator_forcelimited) and
            np.allclose(m.actuator_forcerange, np.column_stack((-LIMITS, LIMITS))),
            "Missing or incorrect force / torque cap")
    require(not m.opt.disableflags & (mj.mjtDisableBit.mjDSBL_CONTACT |
                                    mj.mjtDisableBit.mjDSBL_CONSTRAINT |
                                    mj.mjtDisableBit.mjDSBL_EQUALITY), "Constraints disabled")
    colliders = (m.geom_contype & m.geom_conaffinity & 1).nonzero()[0]
    covered = {m.body(m.geom_bodyid[i]).name.removeprefix(prefix) for i in colliders}
    expected = {f"PSM1_{name}_link" for name in MASS_G if name != "pitch"}
    require(expected | {"PSM1_base_link"} == covered, "Missing PSM collision coverage")
    # Exclusions must be directly connected links or neighbors in the physical
    # loop split across branches by the URDF spanning tree.
    neighbors = {frozenset({m.body(i).name, m.body(m.body_parentid[i]).name})
                 for i in range(1, m.nbody)}
    for a, b in (("base", "yaw"), ("pitch_3", "pitch_4"), ("pitch_5", "insertion"),
                 ("insertion", "adaptor")):
        neighbors.add(frozenset({f"{prefix}PSM1_{a}_link", f"{prefix}PSM1_{b}_link"}))
    require(m.nexclude == 14 and all(
        frozenset({m.body(sig >> 16).name, m.body(sig & 65535).name}) in neighbors
        for sig in m.exclude_signature), "Invalid adjacent-link exclusions")
    pads = [m.geom(f"{prefix}pad_{i}").id for i in (1, 2)]
    require(set(np.flatnonzero((m.geom_contype | m.geom_conaffinity) & 2)) == set(pads),
            "Only the two pad boxes may interact with the sheet")
    for i, g in enumerate(pads):
        require(m.geom_bodyid[g] == m.jnt_bodyid[offset+6+i] and
                m.geom_type[g] == mj.mjtGeom.mjGEOM_BOX and
                m.jnt_type[offset+6+i] == mj.mjtJoint.mjJNT_HINGE, "Pad must rotate with its jaw")
    if m.nflex:
        require(m.nflex == 1 and m.flex_contype[0] == m.flex_conaffinity[0] == 2
                and m.flex_dim[0] == 2 and m.nflexvert > 0
                and m.flex_plasticmode[0] == 2 and m.nplastic == len(m.flex_elemedge),
                "Expected one 2-D sheet with stretch plasticity only")
    return pads


def inspect_arm(m):
    pads = check_structure(m)
    links = {}
    for name, (lo, hi) in MASS_G.items():
        b = m.body(f"PSM1_{name}_link")
        mass, inertia = float(b.mass[0]), b.inertia
        require(lo <= 1000 * mass <= hi, f"Implausible mass for {name}")
        require(np.all(inertia > 0) and 2 * max(inertia) <= sum(inertia)
                and max(inertia) / mass < .6**2, f"Invalid principal moments for {name}")
        links[name] = dict(mass_kg=mass, principal_kg_m2=inertia.tolist())
    total = sum(v["mass_kg"] for v in links.values())
    require(1 <= total <= 2.5 and np.isclose(total, m.body_mass.sum()), "Moving mass out of range")
    # An isolated negative control beyond the physical stop. This is never stepped.
    d = mj.MjData(m)
    d.qpos[6:8] = [-.01, .01]
    mj.mj_forward(m, d)
    depth = max((-1000*c.dist for c in d.contact if set(c.geom) == set(pads)), default=0.)
    require(depth > .01, "Deliberate jaw overlap failed to make a self-contact")
    return dict(moving_mass_kg=total, links=links, self_collision=True,
                collision_geoms=int(np.count_nonzero(m.geom_contype & 1)),
                excluded_pairs=[[m.body(sig >> 16).name, m.body(sig & 65535).name]
                                for sig in m.exclude_signature],
                out_of_range_self_contact_probe_mm=depth, **equality_counts(m),
                effort_limits_Nm_or_N=dict(zip(DRIVES, m.actuator_forcerange[:, 1].tolist())))


def sweep(m, dynamic):
    d = mj.MjData(m)
    lo, hi = m.jnt_range[:7].T
    if dynamic:
        # Slow full excursions, with dwell at each end for the finite-gain servos.
        # 36 s per leg keeps the longest travel (roll) below 0.4 rad/s.
        t = np.arange(0, 37, m.opt.timestep)
        phase = np.clip((t - .5) / 36, 0, 1)
        up = .5 - .5 * np.cos(np.pi * phase)
        u = np.r_[up, up[::-1]]
        targets = lo + u[:, None] * (hi-lo)
    else:
        lines = np.tile((lo + hi)/2, (7, 101, 1))
        for i in range(7):
            lines[i, :, i] = np.linspace(lo[i], hi[i], 101)
        targets = np.vstack([lines.reshape(-1, 7), list(product(*zip(lo, hi))),
                             np.random.default_rng(0).uniform(lo, hi, (4096, 7))])
    q = np.column_stack([targets, -targets[:, 6], targets[:, 1, None] * RATIOS])
    d.qpos[:] = q[0]
    roll = m.joint("roll").id
    site = m.site("cannula_axis").id
    rows = np.empty((len(q), 13 + 12))
    vmax = depth = 0.
    touches = 0
    for k, row in enumerate(q):
        d.ctrl[:] = row[:8]
        if dynamic:
            mj.mj_step(m, d)
        else:
            d.qpos[:] = row
            mj.mj_forward(m, d)
        # Both lines must pass through world origin. The cannula follows the passive
        # branch independently of the roll axis on the actuated DH chain.
        rows[k, :13] = d.qpos
        rows[k, 13:16] = d.xanchor[roll]
        rows[k, 16:19] = d.xaxis[roll]
        rows[k, 19:22] = d.site_xpos[site]
        rows[k, 22:25] = d.site_xmat[site, 2::3]
        vmax = max(vmax, np.abs(d.qvel).max())
        if d.ncon:
            touches += 1
            depth = max(depth, -1000*d.contact.dist.min())
            require(depth < .001, f"PSM collision at pose {k}, {depth} mm")
    require(not d.warning.number.any() and np.isfinite(rows).all() and vmax < .401,
            "Unstable arm sweep")
    if dynamic:
        require(abs(d.time - len(q)*m.opt.timestep) < 1e-8, "Arm simulation reset")
    shaft, guide = (1000*np.linalg.norm(np.cross(rows[:, i:i+3], rows[:, i+3:i+6]), axis=1).max()
                    for i in (13, 19))
    residuals = np.abs(rows[:, 8:13] - rows[:, 1, None]*RATIOS).max(axis=0)
    ranges = np.stack([rows[:, :8].min(axis=0), rows[:, :8].max(axis=0)], axis=1)
    require(np.allclose(ranges, m.jnt_range[:8], atol=.002), f"Incomplete sweep {ranges}")
    require(max(shaft, guide) < 1 and max(residuals) < 1e-4,
            f"RCM error {shaft}/{guide} mm, mimic residuals {residuals} rad")
    return dict(samples=len(q), shaft_rcm_max_mm=shaft, cannula_rcm_max_mm=guide,
                mimic_max_rad=max(residuals), mimic_by_joint_rad=dict(zip(MIMICS, residuals.tolist())),
                measured_ranges=dict(zip(DRIVES, ranges.tolist())), max_abs_qvel=vmax,
                touching_samples=touches, max_self_penetration_mm=depth, warnings=0)


def check_arm():
    model = mj.MjModel.from_xml_path(str(PSM))
    return dict(**inspect_arm(model), fk=sweep(model, False), dynamic=sweep(model, True))
