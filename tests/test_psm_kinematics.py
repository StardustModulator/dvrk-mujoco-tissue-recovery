"""Our Classic PSM model against the official URDF, with negative controls."""
import os
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
import pytest

from dvrk_tissue_recovery.assets import PSM_CLASSIC
from dvrk_tissue_recovery.ros2 import psm_urdf_check as check
from dvrk_tissue_recovery.ros2.psm_kinematics import (
    ARM_JOINTS, LIMITS, REVISION, URDF_JOINTS, forward, inverse, jacobian, transform,
)

ROOT = Path(__file__).resolve().parents[1]
# Set DVRK_MODEL_DIR to a clone of jhu-dvrk/dvrk_model. The default is where the
# development machine keeps one.
CLONE = Path(os.environ.get("DVRK_MODEL_DIR", ROOT.parent / "sor13" / "jhu-dvrk_dvrk_model"))


@pytest.fixture(scope="module")
def checks():
    return {c.name: c for c in check.audit()}


def test_every_mismatch_is_documented_and_every_entry_still_applies(checks):
    assert {name for name, c in checks.items() if not c.matches} == set(check.DISCREPANCIES)
    assert all(c.documented for c in checks.values())


def test_arm_chain_matches_the_urdf(checks):
    """The kinematics proper. None of the documented differences is in here."""
    for name in ARM_JOINTS:
        for part in ("type", "links", "axis", "zero", "origin", "orientation", "limits"):
            assert checks[f"{name}.{part}"].matches, (name, part)
    assert checks["fk.position"].error < 5e-7 and checks["fk.orientation"].error < 2e-6
    assert checks["rcm.shaft_offset"].error < 1e-9


def test_reference_values_are_spelled_out():
    """Literals, so that the record and the model cannot drift together unnoticed."""
    assert URDF_JOINTS["insertion"].xyz == (0., .4318, 0.)
    assert URDF_JOINTS["roll"].xyz == (0., 0., .4162)
    assert URDF_JOINTS["wrist_yaw"].xyz == (.0091, 0., 0.)
    np.testing.assert_array_equal(LIMITS, [
        [-1.5707, 1.5707], [-.7854, .7854], [0., .24], [-4.53786, 4.53786],
        [-1.39626, 1.39626], [-1.39626, 1.39626]])
    # With zero insertion the wrist is 15.6 mm short of the remote center.
    wrist = forward(np.zeros(6))[:3, 3]
    np.testing.assert_allclose(wrist, [0., 0., .4318 - .4162 - .0091], atol=1e-6)


def test_known_differences_have_the_stated_size(checks):
    for name in ("jaw_1", "jaw_2"):
        assert checks[f"{name}.closed_limit"].error == pytest.approx(np.deg2rad(10), abs=1e-6)
        assert checks[f"{name}.open_limit"].matches
    assert checks["tool.position"].error == pytest.approx(.0069, abs=1e-9)
    assert checks["base.orientation"].error == pytest.approx(np.pi, abs=1e-6)


def edit_shaft(m):
    m.body("PSM1_roll_link").pos[2] = .4670  # the Si instrument


def edit_limit(m):
    m.joint("pitch").range[1] = .925


def edit_axis(m):
    m.joint("wrist_yaw").axis[:] = [0., 0., -1.]


def edit_mimic(m):
    m.eq_data[np.flatnonzero(m.eq_obj1id == m.joint("pitch_4").id)[0], 1] = 1.


def edit_remote_center(m):
    m.body("PSM1_pitch_link").pos[0] = 2e-5


def edit_jaw(m):
    # Repairs a documented difference, which makes its entry obsolete.
    m.joint("jaw_1").range[0] = .5 * -.349066


@pytest.mark.parametrize("edit, expected", [
    (edit_shaft, {"roll.origin", "fk.position"}),
    (edit_limit, {"pitch.limits"}),
    (edit_axis, {"wrist_yaw.axis", "fk.orientation"}),
    (edit_mimic, {"pitch_4.mimic_ratio"}),
    (edit_remote_center, {"pitch.origin", "fk.position", "rcm.shaft_offset"}),
    (edit_jaw, {"jaw_1.closed_limit"}),
])
def test_audit_reports_an_edited_model(edit, expected):
    model = mj.MjModel.from_xml_path(str(PSM_CLASSIC))
    edit(model)
    assert {c.name for c in check.audit(model) if not c.documented} == expected


def test_command_line_status(monkeypatch, capsys):
    assert check.main([]) == 0
    assert "10 differ" in capsys.readouterr().out
    monkeypatch.delitem(check.DISCREPANCIES, "tool.position")
    assert check.main([]) == 1
    assert "NOT DOCUMENTED" in capsys.readouterr().out


def test_jacobian_and_inverse():
    rng = np.random.default_rng(3)
    tool = transform((0., .0069, 0.), (.1, -.2, .3))
    for q in rng.uniform(.8 * LIMITS[:, 0], .8 * LIMITS[:, 1], (20, 6)) + [0, 0, .03, 0, 0, 0]:
        jac = jacobian(q, tool)
        for i, step in enumerate(1e-6 * np.eye(6)):
            a, b = forward(q - step, tool), forward(q + step, tool)
            np.testing.assert_allclose((b - a)[:3, 3] / 2e-6, jac[:3, i], atol=1e-7)
            spin = (b[:3, :3] - a[:3, :3]) @ a[:3, :3].T / 2e-6
            np.testing.assert_allclose([spin[2, 1], spin[0, 2], spin[1, 0]], jac[3:, i], atol=1e-5)
        goal = forward(q, tool)
        near = np.clip(q + rng.normal(0., .01, 6) * [1, 1, .1, 1, 1, 1], *LIMITS.T)
        np.testing.assert_allclose(forward(inverse(goal, near, tool), tool), goal, atol=1e-9)
    # Out of reach, the result stays inside the joint limits.
    goal = forward([0., 0., .24, 0., 0., 0.])
    goal[2, 3] -= .05
    q = inverse(goal, [0., 0., .2, 0., 0., 0.])
    assert (q >= LIMITS[:, 0]).all() and (q <= LIMITS[:, 1]).all()


def _head(clone):
    result = subprocess.run(["git", "-C", str(clone), "rev-parse", "HEAD"],
                            capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else ""


def test_record_equals_the_official_files():
    """The only test that reads upstream. Elsewhere the record stands in for it."""
    if not (CLONE / "package.xml").is_file():
        pytest.skip("No clone of jhu-dvrk/dvrk_model. Set DVRK_MODEL_DIR")
    if _head(CLONE) != REVISION:
        pytest.skip(f"The clone is not at {REVISION}")
    assert check.stale_records(CLONE) == []
    assert 'name="instrument" default="400006"' in (CLONE / "urdf/Classic/PSM1.urdf.xacro").read_text()
    for path in {joint.source for joint in URDF_JOINTS.values()}:
        assert "<inertial" not in (CLONE / path).read_text()
    shaft = (CLONE / URDF_JOINTS["roll"].source).read_text()
    assert f'<cylinder radius="{check.SHAFT_RADIUS_M}" length="{check.SHAFT_LENGTH_M}"/>' in shaft
