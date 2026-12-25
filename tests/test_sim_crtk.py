"""Regression checks for the sensorless API and the physical evaluation boundary."""
import inspect
from math import radians

import mujoco as mj
import numpy as np
import pytest

from dvrk_tissue_recovery import MoveHandle
from dvrk_tissue_recovery.assets import asset_paths
from dvrk_tissue_recovery.contracts import (
    CRTKArmProtocol, CRTKJawProtocol, CRTKLocalProtocol, CRTKObservation, FaultSpec,
    MoveHandleProtocol,
)
from dvrk_tissue_recovery.sim import DVRKTissueEnv, Specimen, Trial, equality_counts
from dvrk_tissue_recovery.sim.arm import MASS_G, RATIOS
from dvrk_tissue_recovery.sim.scene import CLOSE, LENGTH, MASS, OPEN, START


def test_crtk_protocol_and_si_samples():
    env = DVRKTissueEnv()
    obs = env.reset()
    arm, jaw = env.arm, env.arm.jaw
    assert isinstance(obs, CRTKObservation)
    assert isinstance(arm, CRTKArmProtocol)
    assert isinstance(jaw, CRTKJawProtocol)
    assert isinstance(arm.local, CRTKLocalProtocol)
    assert obs.timestamp == 0. and obs.oracle_tension_N is None
    assert arm.enable() and arm.home(timeout=0.)
    assert arm.operating_state() == "ENABLED"
    for endpoint, protocol in ((arm, CRTKArmProtocol), (jaw, CRTKJawProtocol)):
        for name, fn in vars(protocol).items():
            if name.startswith("_") or not callable(fn):
                continue
            actual = inspect.signature(getattr(type(endpoint), name))
            assert actual.parameters == inspect.signature(fn).parameters
    assert {name for name in dir(jaw) if not name.startswith("_")} == {
        "measured_js", "measured_jp", "measured_jv", "measured_jf", "setpoint_js", "servo_jp",
        "move_jp", "servo_jf", "open", "close",
    }

    obs = env.step()
    assert obs.timestamp == pytest.approx(env.dt)
    assert obs.visual_edge.timestamp == obs.timestamp
    # The transmission can displace the measured slide a few microns at rest.
    insertion = obs.joint_pos[2]
    assert arm.setpoint_js()[0][2] == pytest.approx(START)
    assert insertion == pytest.approx(START, abs=1e-5)
    assert obs.jaw_pos == pytest.approx(OPEN)
    assert obs.ee_vel.shape == (6,)
    for endpoint, n in ((arm, 6), (jaw, 1)):
        for js in (endpoint.measured_js(), endpoint.setpoint_js()):
            pos, vel, effort, time = js
            assert isinstance(time, float) and time == obs.timestamp
            assert all(a.shape == (n,) and a.dtype == np.float64 for a in (pos, vel, effort))
        for getter in (endpoint.measured_jp, endpoint.measured_jf):
            value, time = getter()
            assert value.shape == (n,) and time == obs.timestamp
    np.testing.assert_array_equal(arm.measured_jv()[0], obs.joint_vel)
    np.testing.assert_array_equal(arm.measured_jf()[0], obs.joint_effort)
    np.testing.assert_array_equal(arm.measured_js()[2], obs.joint_effort)
    assert jaw.measured_jf()[0][0] == obs.jaw_effort
    wrench, time = arm.measured_cf()
    assert wrench.shape == (6,) and np.isfinite(wrench).all() and time == obs.timestamp
    for getter in (arm.measured_cp, arm.local.measured_cp, arm.local_measured_cp, arm.setpoint_cp):
        cp, time = getter()
        assert cp.shape == (4, 4) and time == obs.timestamp
        np.testing.assert_allclose(cp[3], [0, 0, 0, 1])
        np.testing.assert_allclose(cp[:3, :3].T @ cp[:3, :3], np.eye(3), atol=1e-10)
        assert np.linalg.det(cp[:3, :3]) == pytest.approx(1.)
    assert obs.ee_pose[2, 3] == pytest.approx(insertion + .0004)
    assert arm.local_measured_cp()[0][2, 3] == pytest.approx(-insertion - .0004)
    obs.joint_pos[:] = 9
    assert arm.measured_jp()[0][2] == insertion


def test_commands_are_applied_by_drives():
    env = DVRKTissueEnv()
    arm, jaw = env.arm, env.arm.jaw
    close = jaw.close()
    assert isinstance(close, MoveHandle) and isinstance(close, MoveHandleProtocol)
    assert close.wait(is_busy=True)
    assert not close.wait(timeout=0.)
    env.step()
    assert CLOSE < env.data.ctrl[6] < OPEN
    assert close.wait() and not close.is_busy()
    assert jaw.setpoint_js()[0][0] == pytest.approx(CLOSE)
    np.testing.assert_allclose(env.data.ctrl[6:], [CLOSE, -CLOSE])
    assert CLOSE < jaw.measured_jp()[0][0] < OPEN
    assert jaw.open().wait()
    assert jaw.setpoint_js()[0][0] == pytest.approx(OPEN)
    np.testing.assert_allclose(env.data.ctrl[6:], [OPEN, -OPEN])
    jaw.servo_jf(np.array([-.001]))
    env.step()
    assert jaw.setpoint_js()[2][0] == -.001
    np.testing.assert_allclose(env.data.actuator_force[6:], [-.0005, .0005])
    opening = jaw.move_jp(np.array([OPEN]))
    jp = arm.measured_jp()[0]
    jp[2] -= .001
    move = arm.move_jp(jp)
    assert isinstance(move, MoveHandle) and isinstance(move, MoveHandleProtocol)
    assert move.is_busy() and arm.is_busy()
    assert not move.wait(timeout=env.dt)
    assert jp[2] < env.data.ctrl[2] < START
    assert move.wait(is_busy=False) and opening.wait()
    assert not arm.is_busy()
    np.testing.assert_array_equal(arm.setpoint_js()[0], jp)
    cp = arm.setpoint_cp()[0]
    cp[:3, 3] += [.001, -.001, -.001]
    move = arm.move_cp(cp)
    assert move.wait(is_busy=True)
    env.step()
    assert 0. < arm.setpoint_cp()[0][0, 3] < cp[0, 3]
    assert move.wait()
    np.testing.assert_allclose(arm.setpoint_cp()[0], cp, atol=1e-8)
    for _ in range(20):
        obs = env.step()
    np.testing.assert_allclose(obs.ee_pose[:3, 3], cp[:3, 3], atol=.00025)
    with pytest.raises(ValueError):
        arm.servo_cp(np.zeros((4, 4)))
    with pytest.raises(ValueError):
        jaw.servo_jp(np.array([np.nan]))


@pytest.mark.parametrize("active", ["true", "false"])
def test_equality_inspection_detects_forbidden_constraints(active):
    m = mj.MjModel.from_xml_string(f"""
        <mujoco>
          <worldbody><body name="a"><freejoint/><geom size=".01"/></body></worldbody>
          <equality>
            <weld body1="a" active="false"/>
            <connect body1="a" anchor="0 0 0" active="{active}"/>
          </equality>
        </mujoco>""")
    assert equality_counts(m) == dict(neq=2, mimics=0, neq_grasp=2, welds=1, connects=1)


@pytest.mark.parametrize("mode, nx, ny", [("fast", 7, 10), ("hires", 9, 14)])
def test_scene_and_linkage(mode, nx, ny):
    vertices = nx*ny
    paths = asset_paths()
    assert set(paths) == {"scene", "tissue_fast", "tissue_hires", "psm_classic"}
    assert all(p.is_file() for p in paths.values())
    env = DVRKTissueEnv(tissue_mode=mode)
    m, d = env.model, env.data
    assert m.nflexvert == vertices and m.nflex == 1 and m.ncam >= 3
    assert {"endoscope", "oblique_3q", "arm_overview"} <= {m.camera(i).name for i in range(m.ncam)}
    assert m.geom("no_go").type[0] == mj.mjtGeom.mjGEOM_CAPSULE
    assert m.opt.cone == mj.mjtCone.mjCONE_ELLIPTIC
    assert m.flex_radius[0] == pytest.approx(.0013)
    assert MASS == pytest.approx(.022*.036*.0026*1000)
    assert m.opt.timestep == .0005
    assert m.nplastic == len(m.flex_elemedge)
    assert np.count_nonzero(m.flex_vertbodyid == 0) == nx
    assert np.ptp(m.body_pos[m.flex_vertbodyid[env.evaluator.free], 1]) == pytest.approx(.022)
    assert abs(d.flexvert_xpos[:, 2].max() - env.evaluator.rest_edge[2] - LENGTH) < .0003
    assert equality_counts(m) == dict(neq=5, mimics=5, neq_grasp=0, welds=0, connects=0)
    assert np.all(m.eq_obj2id == m.joint("arm/pitch").id)
    np.testing.assert_array_equal(m.eq_data[:, 1], RATIOS[m.eq_obj1id - m.joint("arm/pitch_2").id])
    total = 0.
    for name, (lo, hi) in MASS_G.items():
        body = m.body(f"arm/PSM1_{name}_link")
        total += body.mass[0]
        assert lo <= body.mass[0] * 1000 <= hi
        assert np.all(body.inertia > 0)
        assert 2 * body.inertia.max() <= body.inertia.sum()
    assert 1. < total < 2.5
    flap_mass = m.body_mass[m.flex_vertbodyid[m.flex_vertbodyid != 0]].sum()
    assert flap_mass == pytest.approx(MASS * (vertices - nx) / vertices)
    for _ in range(4):
        obs = env.step_cartesian_velocity([0., 0., -.001], OPEN)
        assert np.isfinite(obs.ee_pose).all()
        for field in (d.qpos, d.qvel, d.qacc, d.flexvert_xpos, d.efc_force):
            assert np.isfinite(field).all()
    assert not d.warning.number.any()
    assert env.evaluator.plastic_max == 0.


def _pull(env, stroke, *, release=False):
    """Ramp the pinch, pull over 500 ms, then hold, optionally release."""
    samples = []
    for i in range(125 if release else 86):
        jaw = CLOSE + (OPEN - CLOSE) * max(0., 1 - i / 15, min(1., (i - 85) / 15))
        vz = -stroke * np.pi * np.sin(np.pi * (i + .5 - 25) / 50) if 25 <= i < 75 else 0.
        obs = env.step_cartesian_velocity(np.array([0., 0., vz]), jaw)
        samples.append((obs.joint_effort[2], env.evaluator.traction_N, obs.visual_edge.stretch_m))
    return np.array(samples).T


@pytest.mark.slow
def test_plastic_deformation_then_reset_and_offscreen_render():
    env = DVRKTissueEnv(oracle=True)
    try:
        _pull(env, .019)
        e = env.evaluator
        assert e.grasped and e.plastic_yield_violated and e.plastic_max > .01
        assert env.data.plastic.max() > 0.
        assert env.step().oracle_tension_N == e.traction_N > 0.
        rgb, field = env.render(width=320, height=240)
        assert rgb.dtype == np.uint8 and rgb.shape == (240, 320, 3) and rgb.std() > 5
        assert field.shape == (7, 10) and field.max() == e.plastic_max
        assert env.reset().timestamp == 0.
        assert e.plastic_max == e.max_plastic_strain == 0.
        assert not e.plastic_strain_field().any()
        assert not e.completed and not e.plastic_yield_violated
        assert e.force_time_product_Ns == 0.
    finally:
        env.close()


@pytest.mark.slow
def test_friction_reversal_and_raw_effort_residual():
    env = DVRKTissueEnv(seed=0)
    drives = env.model.jnt_dofadr[env.model.actuator_trnid[:, 0]]
    assert np.all(env.model.dof_frictionloss[drives] > 0.)
    assert env.model.joint("arm/insertion").damping[0] > 2.
    transmission = env.disturbance
    velocity = np.array([0, 0, .01, 0, 0, 0, 0, 0])
    for _ in range(200):
        transmission.load(velocity)
    reversing = transmission.load(-velocity)[2]
    for _ in range(200):
        steady = transmission.load(-velocity)[2]
    assert reversing > steady + .4
    env.reset()
    raw, force, stretch = _pull(env, .0132, release=True)
    rmse = np.sqrt(np.mean((np.abs(raw) - force)**2))
    assert .8 < rmse < 2.
    assert .010 < stretch.max() < .015 and abs(stretch[-1]) < .0005
    assert 2.5 < force.max() < 3.
    e = env.evaluator
    assert not e.completed and not e.slip_occurred and e.nogo_violated
    assert e.plastic_max == 0.
    assert e.force_time_product_Ns == pytest.approx(env.dt * force.sum(), rel=.05)


def test_faults_replay_and_restore():
    env = DVRKTissueEnv()
    m = env.model
    dry = m.flex_stiffness.copy(), m.flex_bending.copy(), m.flex_yield.copy()
    spec = FaultSpec(seed=17, wet_slip=True, wet_slip_time_s=.02,
                     stiffness_yield_shift=True, young_scale=1.2, yield_scale=.75,
                     trocar_drift=True, visual_occlusion=True, occlusion_start_s=.02,
                     occlusion_duration_s=.02)
    runs = []
    for _ in range(2):
        env.reset(spec)
        np.testing.assert_allclose(m.flex_stiffness, 1.2 * dry[0])
        np.testing.assert_allclose(m.flex_bending, 1.2 * dry[1])
        np.testing.assert_allclose(m.flex_yield, .75 * dry[2])
        assert env.faults.drift_m(1.) == pytest.approx(.01)
        assert env.faults.drift_m(3.) == pytest.approx(-.01)
        rows = []
        for i in range(1, 6):
            obs = env.step()
            assert m.flex_friction[0, 0] == (.72 if i < 2 else .2)
            assert obs.visual_edge.occluded == (2 <= i < 4)
            assert obs.visual_edge.confidence == (0. if 2 <= i < 4 else 1.)
            assert env.data.joint("mount_y").qpos[0] == pytest.approx(env.faults.drift_m(obs.timestamp))
            rows.append(np.r_[obs.joint_effort, obs.ee_pose.ravel(), obs.visual_edge.edge_pos_m])
        runs.append(rows)
    np.testing.assert_array_equal(*runs)
    env.reset(FaultSpec())
    assert m.flex_friction[0, 0] == .72
    np.testing.assert_array_equal(m.flex_stiffness, dry[0])
    np.testing.assert_array_equal(m.flex_bending, dry[1])
    np.testing.assert_array_equal(m.flex_yield, dry[2])
    assert env.data.joint("mount_y").qpos[0] == env.data.joint("mount_y").qvel[0] == 0.


@pytest.mark.slow
def test_wet_slip_detaches_closed_grasp():
    env = DVRKTissueEnv(fault_spec=FaultSpec(wet_slip=True, wet_slip_time_s=.55))
    _, force, stretch = _pull(env, .0132)
    assert stretch[54] > .006 and force[54] > .8
    assert force[-1] == 0. and abs(stretch[-1]) < .0005
    assert env.evaluator.slip_occurred and not env.evaluator.grasped and not env.evaluator.recovered
    assert env.evaluator.plastic_max == 0.
    assert env.arm.jaw.measured_jp()[0][0] < .06


def test_trocar_drift_along_vessel_axis_does_not_change_radial_clearance():
    env = DVRKTissueEnv(fault_spec=FaultSpec(trocar_drift=True))
    e = env.evaluator
    assert e.clearance_m > 0.
    for _ in range(75):
        obs = env.step_cartesian_velocity([0., 0., -.0104], OPEN)
    tip = obs.ee_pose[:3, 3]
    assert tip[1] == pytest.approx(env.faults.drift_m(obs.timestamp), abs=2e-6)
    assert abs(env.arm.local_measured_cp()[0][1, 3]) < 2e-6
    assert e.clearance_m == pytest.approx(np.linalg.norm((tip - e.nogo_center_m)[[0, 2]]) - e.nogo_radius_m)
    assert e.nogo_violated and e.min_clearance_m < 0.
    assert abs(obs.visual_edge.stretch_m) < .0001


def test_untimed_samples_and_moving_frame():
    env = DVRKTissueEnv(fault_spec=FaultSpec(trocar_drift=True))
    arm = env.arm
    obs = env.step()
    for endpoint in (arm, arm.jaw):
        js = endpoint.measured_js(extra=False)
        assert len(js) == 3
        for getter, value in zip((endpoint.measured_jp, endpoint.measured_jv, endpoint.measured_jf), js):
            np.testing.assert_array_equal(getter(extra=False), value)
    for getter in (arm.measured_cp, arm.local.measured_cp, arm.measured_cv, arm.measured_cf):
        value, timestamp = getter(extra=True)
        assert timestamp == obs.timestamp
        np.testing.assert_array_equal(getter(extra=False), value)
        value[:] = 42
        assert not np.any(getter(extra=False) == 42)
    base = np.eye(4)
    base[:3, :3] = env.data.body("trocar").xmat.reshape(3, 3)
    base[:3, 3] = env.data.body("trocar").xpos
    np.testing.assert_allclose(base @ arm.local.measured_cp(False), obs.ee_pose)
    np.testing.assert_array_equal(arm.measured_cv(False), obs.ee_vel)
    assert obs.ee_vel[1] > .01
    # Request a stationary world tip. The relative setpoint must cancel drift.
    start = arm.setpoint_cp()[0]
    arm.servo_cv(np.zeros(6))
    dy = arm.setpoint_cp()[0][1, 3] - start[1, 3]
    assert dy == pytest.approx(-env.data.joint("mount_y").qvel[0] * env.dt, abs=1e-8)


def test_jaw_virtual_commands_and_physical_hinge_range():
    env = DVRKTissueEnv()
    jaw = env.arm.jaw
    for angle, expected in ((radians(-20), CLOSE), (radians(60), OPEN), (.31, .31)):
        assert jaw.move_jp([angle]).wait()
        np.testing.assert_allclose(jaw.setpoint_js()[0], [expected])
        np.testing.assert_allclose(env.data.ctrl[6:], [expected, -expected])
    assert jaw.open(.15).wait()
    assert jaw.setpoint_js()[0][0] == pytest.approx(.15)
    for angle in (-.01, .8):
        with pytest.raises(ValueError, match="hinge limits"):
            jaw.servo_jp(angle)


def test_cancel_hold_free_disable_and_reset():
    env = DVRKTissueEnv()
    arm = env.arm
    goal = arm.measured_jp(False)
    goal[2] -= .005
    move, jaw = arm.move_jp(goal), arm.jaw.close()
    env.step()
    arm.servo_jp(goal)
    assert not move.is_busy() and not move.wait()
    assert jaw.is_busy() and arm.is_busy()
    assert arm.hold()
    assert not jaw.wait() and not arm.is_busy()
    np.testing.assert_array_equal(arm.setpoint_js()[0], arm.measured_jp(False))
    np.testing.assert_array_equal(arm.jaw.setpoint_js()[0], arm.jaw.measured_jp(False))
    assert arm.free() and arm.operating_state() == "ENABLED"
    env.step()
    np.testing.assert_array_equal(env.data.actuator_force, 0.)
    assert arm.hold()
    env.step()
    assert np.all(env.model.actuator_biasprm[:, 1] < 0.)
    arm.jaw.servo_jf(-.002)
    move = arm.move_jp(goal)
    assert arm.disable() and arm.operating_state() == "DISABLED"
    assert not arm.is_homed() and not arm.home() and not move.wait()
    with pytest.raises(RuntimeError, match="disabled"):
        arm.servo_cf(np.ones(6))
    with pytest.raises(RuntimeError, match="disabled"):
        arm.jaw.close()
    env.step()
    np.testing.assert_array_equal(env.data.actuator_force, 0.)
    assert arm.enable() and arm.home() and arm.is_homed()
    move = arm.move_jp(goal)
    arm.jaw.servo_jf(.001)
    env.reset()
    assert not move.wait() and not arm.is_busy()
    assert np.all(env.model.actuator_biasprm[:, 1] < 0.)
    assert env.data.ctrl[2] == START and env.data.ctrl[6] == OPEN


def test_world_twist_and_wrench_control_use_tool_jacobian():
    import mujoco as mj
    from scipy.spatial.transform import Rotation

    env = DVRKTissueEnv()
    arm = env.arm
    cp, _ = arm.setpoint_cp()
    twist = np.array([.003, -.002, -.001, .02, .04, -.03])
    arm.servo_cv(twist)
    target = arm.setpoint_cp()[0]
    np.testing.assert_allclose((target[:3, 3] - cp[:3, 3]) / env.dt, twist[:3], atol=1e-5)
    rotation = Rotation.from_matrix(target[:3, :3] @ cp[:3, :3].T)
    np.testing.assert_allclose(rotation.as_rotvec() / env.dt, twist[3:], atol=5e-5)
    obs = env.step()
    jac = np.empty((6, env.model.nv))
    mj.mj_jac(env.model, env.data, jac[:3], jac[3:], obs.ee_pose[:3, 3].copy(),
              env.model.body("arm/PSM1_wrist_yaw_link").id)
    np.testing.assert_allclose(arm.measured_cv(False), jac @ env.data.qvel, atol=1e-12)
    wrench = np.array([.15, -.08, .05, .001, -.002, .0001])
    expected = jac[:, 1:7].T @ wrench
    arm.servo_cf(wrench)
    np.testing.assert_allclose(arm.setpoint_js()[2], expected)
    env.step()
    np.testing.assert_allclose(env.data.actuator_force[:6], expected)
    arm.servo_cf([0., 0., 100., 0., 0., 0.])
    env.step()
    assert env.data.actuator_force[2] == env.model.actuator_forcerange[2, 1]
    arm.servo_jp(arm.measured_jp(False))
    env.step()
    assert np.all(env.model.actuator_biasprm[:, 1] < 0.)
    for command in (arm.servo_cv, arm.servo_cf):
        with pytest.raises(ValueError):
            command(np.full(6, np.nan))
        with pytest.raises(ValueError):
            command(np.zeros(3))


def test_cartesian_move_interpolates_orientation_on_the_short_arc():
    from scipy.spatial.transform import Rotation

    env = DVRKTissueEnv()
    arm = env.arm
    start = arm.setpoint_cp()[0]
    goal = start.copy()
    goal[:3, :3] = Rotation.from_rotvec([0., 0., .1]).as_matrix() @ start[:3, :3]
    move = arm.move_cp(goal)
    samples = []
    while move.is_busy():
        env.step()
        cp, _ = arm.setpoint_cp()
        np.testing.assert_allclose(cp[:3, 3], start[:3, 3], atol=1e-9)
        samples.append(Rotation.from_matrix(cp[:3, :3] @ start[:3, :3].T).as_rotvec())
    assert len(samples) > 2 and np.all(np.diff(np.array(samples)[:, 2]) > 0)
    np.testing.assert_allclose(np.array(samples)[:, :2], 0., atol=1e-9)
    np.testing.assert_allclose(arm.setpoint_cp()[0], goal, atol=1e-9)


@pytest.mark.parametrize("mode", ["fast", "hires"])
def test_contact_only_newton_hold_and_naive_violation(mode):
    result = Trial(Specimen(), "elastic", tissue_mode=mode).run()
    assert result["passed"], result["checks"]
    assert 2.5 <= result["hold_traction_N"] <= 3.
    assert all(3 <= x <= 8 for x in result["samples"]["pinch"]["normal_N"])
    assert result["max_penetration_mm"] < .18 and result["plastic_max"] == 0.
    assert result["min_clearance_mm"] < 0 < result["samples"]["pinch"]["clearance_mm"]


@pytest.mark.slow
def test_cbf_completes_pull_past_vessel():
    from dvrk_tissue_recovery.bench.gate0 import check_steering

    pair = check_steering()
    measured = pair["cbf"]
    assert pair["straight"]["min_clearance_mm"] < 0. < measured["min_clearance_mm"]
    assert measured["max_offset_mm"] > .7
    assert measured["stretch_mm"] > 10.


def test_vessel_shift_is_3d_replayable_and_accepts_scalar_x():
    from dvrk_tissue_recovery.sim.faults import BenchmarkFault, FaultInjector
    from dvrk_tissue_recovery.sim.scene import build

    model = build(tissue_mode="fast")
    injector = FaultInjector(model)
    nominal = model.geom_pos.copy()
    selected = model.geom_matid == model.material("vessel").id
    selected[model.geom("no_go").id] = True
    for shift in [(.0002, -.0001, .0003), (-.001, .0005, -.0006)]:
        for _ in range(2):
            injector.reset(BenchmarkFault(vessel_shift_xyz_m=shift))
            np.testing.assert_allclose(model.geom_pos[selected], nominal[selected] + shift)
            np.testing.assert_array_equal(model.geom_pos[~selected], nominal[~selected])
    injector.reset(BenchmarkFault(vessel_shift_m=.0002))
    np.testing.assert_allclose(model.geom_pos[selected], nominal[selected] + [.0002, 0., 0.])
    injector.reset(FaultSpec())
    np.testing.assert_array_equal(model.geom_pos, nominal)
    for bad in [(np.nan, 0., 0.), (0., 1.)]:
        with pytest.raises(ValueError, match="vessel"):
            injector.reset(BenchmarkFault(vessel_shift_xyz_m=bad))
