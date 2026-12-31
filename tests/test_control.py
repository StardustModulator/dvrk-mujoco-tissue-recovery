"""Controller checks using only the public sensor/estimator contracts."""
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter_ns
from xml.etree import ElementTree

import numpy as np
import pytest

from dvrk_tissue_recovery import control
from dvrk_tissue_recovery.assets import SCENE
from dvrk_tissue_recovery.contracts import (
    CBFCommand, CRTKObservation, EstimatorOutput, RecoveryAction, RegimeEstimate,
    SafetyTier, VisualEdgeObservation,
)
from dvrk_tissue_recovery.control import (
    CapsuleFixture, CylinderFixture, PlaneFixture, ReleasePhase, RobustISSfCBFQP, SafetySupervisor,
    SphereFixture, StripController,
)

PULL = np.array([0., 0., -0.02])
CLOSED = 0.038


def observation(t=0., xyz=(0., 0., 0.), *, occluded=False, jaw=CLOSED):
    pose = np.eye(4)
    pose[:3, 3] = xyz
    return CRTKObservation(
        timestamp=t, joint_pos=np.zeros(6), joint_vel=np.zeros(6), joint_effort=np.zeros(6),
        ee_pose=pose, ee_vel=np.zeros(6), jaw_pos=jaw, jaw_vel=0., jaw_effort=0.,
        visual_edge=VisualEdgeObservation(t, np.zeros(3), np.zeros(3), 0., occluded),
    )


def estimate(regime=RegimeEstimate.ELASTIC, force=0.005, uncertainty=0.001, strain=0.1):
    return EstimatorOutput(
        timestamp=0., tension_hat_N=force, tension_uncertainty_N=uncertainty,
        strain_hat=strain, slip_score=float(regime is RegimeEstimate.SLIP),
        yield_score=float(regime is RegimeEstimate.YIELD_ONSET), regime=regime,
        contact_detected=regime not in (RegimeEstimate.NO_CONTACT, RegimeEstimate.SLIP),
    )


def test_control_firewall():
    for path in Path(control.__file__).parent.rglob("*.py"):
        source = path.read_text().lower()
        assert "mujoco" not in source and "mjdata" not in source, path
    # Catch transitive imports in a fresh interpreter, independent of test order.
    subprocess.run([sys.executable, "-c",
                    "import sys, dvrk_tissue_recovery.control; assert 'mujoco' not in sys.modules"],
                   check=True)


def test_randomized_qp_latency_and_constraints():
    rng = np.random.default_rng(21)
    fixtures = (
        PlaneFixture([1, 1, 0], 0.),
        SphereFixture([0, 0, -0.01], 0.01),
        CylinderFixture([0, -0.01, 0], [1, 0, 0], 0.01),
    )
    qp = RobustISSfCBFQP(pull_axis=[0.3, 0.2, -1], fixtures=fixtures)
    elapsed_ms = []
    for i in range(500):
        pos = rng.uniform(0., 0.002, 3)
        obs = observation(i * 0.002, pos)
        est = estimate(force=rng.uniform(0., 0.05), uncertainty=rng.uniform(0., 0.005),
                       strain=rng.uniform(0., qp.eps_max))
        nominal = rng.uniform(-0.08, 0.08, 3)
        k = rng.uniform(0., 8.) if i % 10 else 0.
        start = perf_counter_ns()
        mount = rng.uniform(-.025, .025, 3)
        cmd = qp.solve(obs, est, nominal, CLOSED, K_eff=k, v_mount=mount)
        elapsed_ms.append((perf_counter_ns() - start) * 1e-6)

        assert cmd.qp_status == "optimal"
        u = cmd.ee_vel_cmd
        assert np.isfinite([*u, cmd.jaw_pos_cmd, cmd.slack_used, cmd.h_force, cmd.h_strain,
                            cmd.h_nogo, cmd.solve_time_ms]).all()
        assert cmd.solve_time_ms > 0 and cmd.slack_used >= 0
        assert np.max(abs(u)) <= qp.v_max
        assert cmd.cbf_active is (cmd.force_barrier_active or cmd.strain_barrier_active
                                  or cmd.nogo_barrier_active)
        axial = qp.pull_axis @ (u + mount)
        assert axial <= qp.alpha_strain * qp.rest_length_m * cmd.h_strain + 1e-10
        assert k * axial + qp.issf_gain * k**2 <= qp.alpha_force * cmd.h_force + cmd.slack_used + 1e-10
        for fixture in fixtures:
            h, n = fixture.barrier(pos)
            assert n @ (u + mount) >= -qp.alpha_nogo * h - 1e-10

    print(f"Median over 500 QP calls: {median(elapsed_ms):.4f} ms")
    assert median(elapsed_ms) < 1.


def test_box_saturation_alone_never_counts_as_cbf():
    qp = RobustISSfCBFQP()
    for sign in (-1., 1.):
        cmd = qp.solve(observation(), estimate(), [0., sign * .03, 0.], CLOSED,
                       v_mount=[0., -sign * .025, 0.])
        assert cmd.qp_status == "optimal" and cmd.velocity_box_active
        assert cmd.ee_vel_cmd[1] == pytest.approx(sign * qp.v_max)
        assert not (cmd.cbf_active or cmd.force_barrier_active or cmd.strain_barrier_active
                    or cmd.nogo_barrier_active)


def test_scene_capsule_signed_distance_and_gradient():
    zone = ElementTree.parse(SCENE).find(".//geom[@name='no_go']")
    assert zone.get("type") == "capsule"
    start, end = np.fromstring(zone.get("fromto"), sep=" ").reshape(2, 3)
    radius = float(zone.get("size"))
    vessel, = StripController(False).qp.fixtures
    assert isinstance(vessel, CapsuleFixture)
    assert vessel.radius_m == radius
    cylinder = CylinderFixture(start, end - start, radius)
    for point, nearest in (
        (start + [.003, -.004, 0.], start),
        (end + [0., .005, -.002], end),
        (vessel.center + [.001, 0., .002], (start + end) / 2.),
        (vessel.center + [.0043, 0., 0.], (start + end) / 2.),
    ):
        h, n = vessel.barrier(point)
        delta = point - nearest
        assert h == pytest.approx(np.linalg.norm(delta) - radius)
        np.testing.assert_allclose(n, delta / np.linalg.norm(delta), atol=1e-12)
        # Outside the segment the infinite cylinder would use a different normal.
        radial = delta * [1., 0., 1.]
        gap, normal = cylinder.barrier(point)
        assert gap == pytest.approx(np.linalg.norm(radial) - radius)
        np.testing.assert_allclose(normal, radial / np.linalg.norm(radial), atol=1e-12)
        for fixture in (vessel, cylinder):
            grad = [(fixture.barrier(point + d)[0] - fixture.barrier(point - d)[0]) / 2e-8
                    for d in np.eye(3) * 1e-8]
            np.testing.assert_allclose(fixture.barrier(point)[1], grad, atol=1e-8)
    h, n = vessel.barrier(start)
    assert h == pytest.approx(-radius)
    assert np.linalg.norm(n) == pytest.approx(1.) and n @ (end - start) == pytest.approx(0.)


@dataclass(frozen=True)
class OnlineEstimate(EstimatorOutput):
    K_hat_N_per_m: float = 0.


def test_online_stiffness_and_uncertainty_refresh_on_every_solve():
    qp = RobustISSfCBFQP(F_max=2.4, alpha_force=12., issf_gain=4.2e-5)
    base = OnlineEstimate(**vars(estimate(force=2., uncertainty=.15)))
    for k, delta in [(180., .15), (260., .15), (260., .35), (180., .15)]:
        est = replace(base, K_hat_N_per_m=k, tension_uncertainty_N=delta)
        cmd = qp.solve(observation(), est, PULL, CLOSED)
        assert cmd.qp_status == "optimal" and cmd.force_barrier_active
        assert cmd.K_eff == k and cmd.tension_uncertainty_N == delta
        assert cmd.h_force == pytest.approx(qp.F_max - 2. - delta)
        assert k * (qp.pull_axis @ cmd.ee_vel_cmd) == pytest.approx(
            qp.alpha_force * cmd.h_force - qp.issf_gain * k**2 + cmd.slack_used)


@pytest.mark.parametrize("recovery", [False, True])
@pytest.mark.parametrize("force,strain", [(3., .2), (.9, .34)])
def test_exact_strip_command_certified_on_moving_capsule_cap(monkeypatch, recovery, force, strain):
    # The cap has nonzero y gradient, so omitting the mount term changes
    # the fixture constraint. Check the exact vector passed out of the QP.
    projected = []
    project = control.cbf_qp._project

    def capture(*args):
        z, rows = project(*args)
        projected.append(z[:3].copy())
        return z, rows

    monkeypatch.setattr(control.cbf_qp, "_project", capture)
    controller = StripController(recovery)
    qp = controller.qp
    action = np.r_[PULL, CLOSED]
    initial = observation(xyz=(0., .0228, .1146))
    initial.visual_edge.edge_pos_m[1] = .0225
    est = OnlineEstimate(**vars(estimate(force=force, uncertainty=.1, strain=strain)))
    first = controller(initial, replace(est, K_hat_N_per_m=180.), action)
    obs = observation(.01, xyz=(0., .023, .1146))
    est = replace(est, K_hat_N_per_m=250., tension_uncertainty_N=.2)
    cmd = controller(obs, est, action)
    assert first.K_eff == 180. and cmd.K_eff == est.K_hat_N_per_m
    assert cmd.h_force == pytest.approx(first.h_force - .1)
    assert cmd.qp_status == "optimal" and len(projected) == 2
    np.testing.assert_array_equal(cmd.ee_vel_cmd, projected[-1])
    assert np.max(abs(cmd.ee_vel_cmd)) <= qp.v_max
    velocity = cmd.ee_vel_cmd + [0., .02, 0.]
    axial = qp.pull_axis @ velocity
    k = est.K_hat_N_per_m
    force_margin = (qp.alpha_force * (qp.F_max - force - est.tension_uncertainty_N)
                    - qp.issf_gain * k**2 + cmd.slack_used - k * axial)
    strain_margin = qp.alpha_strain * (qp.rest_length_m * (qp.eps_max - strain)
                                       - qp.strain_reserve_m) - axial
    h, n = qp.fixtures[0].barrier(obs.ee_pose[:3, 3])
    nogo_margin = n @ velocity + qp.alpha_nogo * (h - qp.nogo_reserve_m)
    assert min(force_margin, strain_margin, nogo_margin) >= -1e-10
    assert cmd.nogo_barrier_active and abs(nogo_margin) < 1e-10
    assert cmd.force_barrier_active == (abs(force_margin) < 1e-10) == (force == 3.)
    assert cmd.strain_barrier_active == (abs(strain_margin) < 1e-10) == (strain == .34)


def test_tightening_and_exact_soft_force_optimum():
    w, k = 1000., 2.
    qp = RobustISSfCBFQP(F_max=0.025, K_eff=k, w_slack=w)
    free, near, limit = [
        qp.solve(observation(), estimate(force=0.020, uncertainty=d), PULL, CLOSED)
        for d in (0., 0.004, 0.005)
    ]
    np.testing.assert_allclose(free.ee_vel_cmd, PULL)
    assert not free.cbf_active and near.cbf_active and limit.cbf_active
    assert limit.h_force == pytest.approx(0.)
    # Analytic minimum of 0.5 (v - v_nom)^2 + w (k v - b)^2 in the active region.
    b = qp.alpha_force * near.h_force - qp.issf_gain * k**2
    expected = (0.02 + 2 * w * k * b) / (1 + 2 * w * k**2)
    assert qp.pull_axis @ near.ee_vel_cmd == pytest.approx(expected)
    assert near.slack_used == pytest.approx(k * expected - b)
    assert qp.pull_axis @ limit.ee_vel_cmd < 0 < expected < 0.02


def test_strain_hard_even_at_zero_stiffness():
    qp = RobustISSfCBFQP(K_eff=0.)
    for margin in (0.01, 0., -0.01):
        est = estimate(strain=qp.eps_max - margin)
        cmd = qp.solve(observation(), est, [0.01, 0., -0.02], CLOSED)
        assert cmd.cbf_active and cmd.qp_status == "optimal"
        assert cmd.slack_used == 0.
        assert qp.pull_axis @ cmd.ee_vel_cmd == pytest.approx(qp.alpha_strain * qp.rest_length_m * margin)
        assert cmd.ee_vel_cmd[0] == pytest.approx(0.01)


@pytest.mark.parametrize("fixture", [
    PlaneFixture([1, 0, 0], 0.01),
    SphereFixture([0, 0, 0], 0.01),
    CylinderFixture([0, 0, 0], [0, 0, 1], 0.01),
])
def test_hard_anatomical_fixture(fixture):
    qp = RobustISSfCBFQP(fixtures=[fixture])
    for gap in (0.0005, 0.):
        pos = np.array([0.01 + gap, 0., 0.])
        cmd = qp.solve(observation(xyz=pos), estimate(), [-1., 0.01, 0.], CLOSED)
        assert cmd.qp_status == "optimal" and cmd.cbf_active
        assert cmd.h_nogo == pytest.approx(gap)
        assert cmd.ee_vel_cmd[0] == pytest.approx(-qp.alpha_nogo * gap)
        assert cmd.ee_vel_cmd[1] == pytest.approx(0.01)
        assert fixture.barrier(pos + cmd.ee_vel_cmd / qp.alpha_nogo)[0] >= -1e-14


def test_force_slack_cannot_relax_fixture_or_box():
    # Force demands positive z, but a plane at z=0 forbids it.
    qp = RobustISSfCBFQP(fixtures=[PlaneFixture([0, 0, -1], 0.)])
    cmd = qp.solve(observation(), estimate(force=0.04), [1., 0., -0.02], CLOSED)
    assert cmd.qp_status == "optimal"
    assert cmd.slack_used > 0.
    np.testing.assert_allclose(cmd.ee_vel_cmd, [qp.v_max, 0., 0.], atol=1e-12)


def test_nearly_parallel_force_and_fixture_rows():
    # In scaled QP coordinates these rows differ only by a tiny slack coefficient.
    axis = [1., 1., 1.]
    qp = RobustISSfCBFQP(pull_axis=axis, K_eff=10., fixtures=[
        PlaneFixture(axis, 0.), PlaneFixture([0, 0, 1], 0.),
    ])
    for _ in range(2):  # cold and warm active sets
        cmd = qp.solve(observation(), estimate(force=0.059), [-0.05, 0.02, 0.07], CLOSED)
        assert cmd.qp_status == "optimal"
        assert cmd.slack_used == pytest.approx(0.71)
        np.testing.assert_allclose(cmd.ee_vel_cmd, [-0.04, 0., 0.04], atol=1e-12)


def test_infeasible_strain_damped_backoff_and_blocked_retreat():
    est = estimate(strain=0.6)
    for gap, expected in [(0.01, 0.01), (0.0001, 0.002), (0., 0.)]:
        qp = RobustISSfCBFQP(fixtures=[PlaneFixture([0, 0, -1], -gap)])
        for _ in range(2):
            cmd = qp.solve(observation(), est, PULL, CLOSED)
            assert cmd.qp_status == "fallback_damped_backoff"
            np.testing.assert_allclose(cmd.ee_vel_cmd, [0., 0., expected])
        # A conflict must not poison the following feasible solve.
        assert qp.solve(observation(), estimate(), PULL, CLOSED).qp_status == "optimal"


def test_fallback_prioritizes_fixture_escape_or_holds_if_impossible():
    # The tip is already inside the plane. Even if strain is infeasible, the
    # fallback must move out when possible, without relaxing either fixture.
    left = PlaneFixture([1, 0, 0], 0.001)
    right = PlaneFixture([-1, 0, 0], 0.001)
    escape = RobustISSfCBFQP(fixtures=[left]).solve(
        observation(), estimate(strain=0.6), PULL, CLOSED,
    )
    assert escape.qp_status == "fallback_damped_backoff"
    np.testing.assert_allclose(escape.ee_vel_cmd, [0.02, 0., 0.01])
    trapped = RobustISSfCBFQP(fixtures=[left, right]).solve(observation(), estimate(), PULL, CLOSED)
    assert trapped.qp_status == "fallback_damped_backoff" and trapped.h_nogo < 0.
    np.testing.assert_array_equal(trapped.ee_vel_cmd, np.zeros(3))


def test_nonfinite_input_and_solver_error(monkeypatch):
    qp = RobustISSfCBFQP()
    bad = qp.solve(observation(), estimate(force=np.nan), PULL, CLOSED)
    assert bad.qp_status == "fallback_damped_backoff"
    np.testing.assert_array_equal(bad.ee_vel_cmd, np.zeros(3))

    def numerical_error(*args):
        raise np.linalg.LinAlgError

    monkeypatch.setattr(control.cbf_qp, "_project", numerical_error)
    cmd = qp.solve(observation(), estimate(), PULL, CLOSED)
    assert cmd.qp_status == "fallback_damped_backoff"
    assert 0 < cmd.ee_vel_cmd[2] < qp.v_max


def test_regrasp_backoff_approach_reclose_then_resume():
    supervisor = SafetySupervisor()
    slip = estimate(RegimeEstimate.SLIP)
    commands = [supervisor.step(observation(t), slip, PULL, CLOSED)
                for t in (0., 0.05, 0.1, 0.2, 0.249)]
    for cmd in commands:
        assert cmd.safety_tier is SafetyTier.TIER1_RECOVERY
        assert cmd.recovery_action is RecoveryAction.REGRASP and cmd.retry_count == 1
    assert commands[0].ee_vel_cmd[2] > 0 > commands[2].ee_vel_cmd[2]
    assert CLOSED < commands[1].jaw_pos_cmd < commands[2].jaw_pos_cmd
    assert commands[2].jaw_pos_cmd > commands[3].jaw_pos_cmd > commands[4].jaw_pos_cmd
    assert commands[4].jaw_pos_cmd == pytest.approx(CLOSED, abs=0.0001)
    resumed = supervisor.step(observation(0.26), estimate(), PULL, CLOSED)
    assert resumed.safety_tier is SafetyTier.NOMINAL and resumed.retry_count == 1
    np.testing.assert_allclose(resumed.ee_vel_cmd, PULL)


def test_compliant_unload_and_recovery_fixture_filtering():
    yielding = estimate(RegimeEstimate.YIELD_ONSET, force=0.01)
    supervisor = SafetySupervisor()
    first = supervisor.step(observation(jaw=0.04), yielding, PULL, 0.2)
    more = supervisor.step(observation(0.05), replace(yielding, tension_hat_N=0.02), PULL, 0.2)
    assert first.recovery_action is RecoveryAction.COMPLIANT_UNLOAD
    assert first.safety_tier is SafetyTier.TIER1_RECOVERY
    assert more.ee_vel_cmd[2] > first.ee_vel_cmd[2] > 0
    assert first.jaw_pos_cmd == more.jaw_pos_cmd == 0.04
    qp = RobustISSfCBFQP(fixtures=[PlaneFixture([0, 0, -1], 0.)])
    blocked = SafetySupervisor(qp).step(observation(), yielding, PULL, CLOSED)
    assert blocked.cbf_active and blocked.ee_vel_cmd[2] == pytest.approx(0.)


def test_exhausted_retries_gentle_stop_latch_and_reset():
    supervisor = SafetySupervisor(max_retries=2)
    slip = estimate(RegimeEstimate.SLIP)
    for i in range(2):
        cmd = supervisor.step(observation(i * 0.25), slip, PULL, CLOSED)
        assert cmd.retry_count == i + 1 and cmd.recovery_action is RecoveryAction.REGRASP
    jaws = []
    for t in (0.5, 0.55, 0.60, 0.65, 0.70, 5., 6.):
        cmd = supervisor.step(observation(t), slip if t in (0.5, 6.) else estimate(), PULL, CLOSED)
        assert cmd.safety_tier is SafetyTier.TIER2_RASE_STOP and cmd.auto_resume_locked
        assert cmd.recovery_action is RecoveryAction.RASE_STOP_RELEASE
        assert cmd.retry_count == 2 and cmd.qp_status == "rase_stop"
        np.testing.assert_array_equal(cmd.ee_vel_cmd, np.zeros(3))
        jaws.append(cmd.jaw_pos_cmd)
    assert jaws[0] == CLOSED and np.all(np.diff(jaws[:5]) > 0.)
    assert jaws[2] == pytest.approx((CLOSED + supervisor.jaw_open_rad) / 2)
    np.testing.assert_allclose(jaws[4:], supervisor.jaw_open_rad)
    supervisor.operator_reset()
    restarted = supervisor.step(observation(7.), estimate(), PULL, CLOSED)
    assert restarted.safety_tier is SafetyTier.NOMINAL
    assert not restarted.auto_resume_locked and restarted.retry_count == 0
    np.testing.assert_allclose(restarted.ee_vel_cmd, PULL)


def test_saturation_timeout_and_occluded_deadlock():
    supervisor = SafetySupervisor()
    saturated = estimate(RegimeEstimate.OCCLUDED, strain=supervisor.qp.eps_max)
    first = supervisor.step(observation(), saturated, PULL, CLOSED)
    assert first.safety_tier is SafetyTier.NOMINAL and first.cbf_active
    assert first.ee_vel_cmd[2] == pytest.approx(0.)
    unload = supervisor.step(observation(0.13), saturated, PULL, CLOSED)
    assert unload.recovery_action is RecoveryAction.COMPLIANT_UNLOAD
    assert unload.ee_vel_cmd[2] > 0.
    assert supervisor.step(observation(0.31), saturated, PULL, CLOSED).auto_resume_locked


def test_persistent_violation_and_unrecoverable_fault():
    supervisor = SafetySupervisor()
    high = estimate(force=0.03)
    for t, est in [(0., high), (0.07, estimate()), (0.09, high), (0.15, high)]:
        assert not supervisor.step(observation(t), est, PULL, CLOSED).auto_resume_locked
    assert supervisor.step(observation(0.2), high, PULL, CLOSED).auto_resume_locked
    supervisor.operator_reset()
    assert supervisor.step(observation(), estimate(), PULL, CLOSED,
                           unrecoverable_fault=True).auto_resume_locked
    assert supervisor.step(observation(0.3), estimate(), PULL, CLOSED).auto_resume_locked


@pytest.mark.parametrize("trigger", ["blind", "overload", "slip", "vessel"])
def test_loaded_stop_triggers_guarded_unload_then_latched_freeze(trigger):
    qp = RobustISSfCBFQP(F_max=2.2, issf_gain=1e-5,
                         fixtures=[PlaneFixture([1., 0., 0.], 0.)])
    supervisor = SafetySupervisor(qp, max_retries=0)
    regime = RegimeEstimate.SLIP if trigger == "slip" else RegimeEstimate.ELASTIC
    est = estimate(regime, force=2.3 if trigger == "overload" else 1.5)
    x = -.0002 if trigger == "vessel" else .001
    t = 0.
    if trigger in ("blind", "overload"):
        # Blindness must time out even if the policy never saturates.
        first = supervisor.step(observation(occluded=trigger == "blind"), est,
                                np.zeros(3), CLOSED, K_eff=220.)
        assert not first.auto_resume_locked
        t = .31 if trigger == "blind" else .11
    obs = observation(t, (x, 0., 0.), occluded=trigger == "blind")
    cmd = supervisor.step(obs, est, PULL, CLOSED, K_eff=250., v_mount=(0., .015, 0.))
    assert cmd.auto_resume_locked and cmd.release_phase is ReleasePhase.SAFE_UNLOAD
    assert cmd.qp_status == "optimal" and cmd.K_eff == 250.
    assert len(cmd.qp_samples) == 2 and all(s == "optimal" for s, _ in cmd.qp_samples)
    assert cmd.ee_vel_cmd[2] > 0. and cmd.ee_vel_cmd[1] == pytest.approx(-.015)
    assert cmd.ee_vel_cmd[0] >= -qp.alpha_nogo * x - 1e-10
    assert cmd.jaw_pos_cmd == CLOSED
    for elapsed, force in [(.05, .24), (.1, 1.5), (1., 2.)]:
        cmd = supervisor.step(observation(t + elapsed), estimate(force=force),
                              PULL, CLOSED, v_mount=(0., .015, 0.))
        assert cmd.auto_resume_locked and cmd.release_phase is ReleasePhase.SAFE_RELEASE_FREEZE
        np.testing.assert_array_equal(cmd.ee_vel_cmd, np.zeros(3))
    assert cmd.jaw_pos_cmd == pytest.approx(supervisor.jaw_open_rad)
    supervisor.operator_reset()
    assert supervisor.release_phase is None and not supervisor.auto_resume_locked


def test_blackout_low_motor_sample_cannot_release_a_stretched_strip():
    controller = StripController(recovery=True)
    obs = observation(xyz=(0., 0., .1204), jaw=.14, occluded=True)
    est = estimate(RegimeEstimate.OCCLUDED, force=.10, uncertainty=1.2, strain=.14)
    cmd = controller(obs, est, np.r_[PULL, CLOSED], unrecoverable_fault=True)
    assert cmd.auto_resume_locked and cmd.release_phase is ReleasePhase.SAFE_UNLOAD
    assert cmd.ee_vel_cmd[2] > 0. and cmd.jaw_pos_cmd == CLOSED
    cmd = controller(replace(obs, timestamp=.1), replace(est, strain_hat=.01), np.r_[PULL, CLOSED])
    assert cmd.release_phase is ReleasePhase.SAFE_RELEASE_FREEZE


def test_blocked_unload_respects_fixture_until_timeout():
    vessel = CapsuleFixture([0., -.021, .0043], [0., .021, .0043], .0043)
    qp = RobustISSfCBFQP(F_max=2.2, fixtures=[vessel], K_eff=200., issf_gain=1e-5)
    supervisor = SafetySupervisor(qp)
    loaded = estimate(force=2.)
    for t in (0., .2, supervisor.unload_timeout_s - .001):
        cmd = supervisor.step(observation(t, jaw=.14), loaded, PULL, CLOSED,
                              unrecoverable_fault=t == 0.)
        assert cmd.release_phase is ReleasePhase.SAFE_UNLOAD and cmd.nogo_barrier_active
        assert cmd.qp_status == "optimal" and cmd.jaw_pos_cmd == CLOSED
        np.testing.assert_allclose(cmd.ee_vel_cmd, np.zeros(3), atol=1e-12)
    timeout = supervisor.unload_timeout_s
    for t in (timeout, timeout + supervisor.release_time_s):
        cmd = supervisor.step(observation(t), loaded, PULL, CLOSED)
        assert cmd.auto_resume_locked and cmd.release_phase is ReleasePhase.SAFE_RELEASE_FREEZE
        np.testing.assert_array_equal(cmd.ee_vel_cmd, np.zeros(3))
    assert cmd.jaw_pos_cmd == pytest.approx(supervisor.jaw_open_rad)


def test_invalid_sensor_data_stops_and_latches():
    supervisor = SafetySupervisor()
    cmd = supervisor.step(observation(), estimate(strain=np.nan), PULL, CLOSED)
    assert cmd.auto_resume_locked and cmd.jaw_pos_cmd == CLOSED
    assert supervisor.step(observation(0.5), estimate(), PULL, CLOSED).auto_resume_locked
    supervisor.operator_reset()
    supervisor.step(observation(0.2), estimate(), PULL, CLOSED)
    stopped = supervisor.step(observation(0.1), estimate(), PULL, CLOSED)
    assert stopped.auto_resume_locked
    np.testing.assert_array_equal(stopped.ee_vel_cmd, np.zeros(3))


def test_strip_controller_ablation():
    obs = observation(xyz=(0., 0., .12))
    # The upper tension estimate reaches the flap controller's 3.5 N limit.
    est = estimate(RegimeEstimate.SLIP, force=3.3, uncertainty=.2)
    action = np.r_[PULL, CLOSED]
    filtered = StripController(recovery=False)(obs, est, action)
    assert filtered.h_force == pytest.approx(0.)
    assert filtered.cbf_active and filtered.safety_tier is SafetyTier.NOMINAL
    assert filtered.recovery_action is RecoveryAction.TRACK_POLICY
    full = StripController(recovery=True)(obs, est, action)
    assert full.recovery_action is RecoveryAction.REGRASP
    assert all(isinstance(cmd, CBFCommand) for cmd in (filtered, full))


@pytest.mark.parametrize("force,retreat,stop", [(2., .01, False), (2., 0., True), (3.6, .01, True)])
def test_blind_relief_does_not_mask_stalled_or_measured_overload(force, retreat, stop):
    qp = RobustISSfCBFQP(F_max=3.5, K_eff=200., issf_gain=2e-6)
    supervisor = SafetySupervisor(qp)
    est = estimate(RegimeEstimate.OCCLUDED, force=force, uncertainty=1.6)
    for t in (0., .11):
        obs = observation(t, occluded=True)
        obs.ee_vel[2] = retreat
        cmd = supervisor.step(obs, est, PULL, CLOSED)
        assert cmd.h_force < 0. and cmd.ee_vel_cmd[2] > 0.
    assert cmd.auto_resume_locked is stop


@pytest.mark.parametrize("angle", [0., np.pi/2, np.pi, -np.pi/4])
def test_vessel_reserve_is_isotropic_about_nominal_capsule(angle):
    qp = StripController(recovery=False).qp
    assert qp.nogo_reserve_m == .00050
    np.testing.assert_array_equal(qp.registration_m, np.zeros(3))
    normal = np.array([np.cos(angle), 0., np.sin(angle)])
    obs = observation(xyz=qp.fixtures[0].center + .0047 * normal)
    cmd = qp.solve(obs, estimate(), np.zeros(3), CLOSED)
    assert cmd.qp_status == "optimal" and cmd.nogo_barrier_active
    # A 0.40 mm gap is 0.10 mm inside the reserve, from any direction.
    np.testing.assert_allclose(cmd.ee_vel_cmd, .002 * normal, atol=1e-12)


def test_vessel_lookahead_brakes_high_inward_speed():
    qp = StripController(recovery=False).qp
    obs = observation(xyz=(.0013, 0., .1124))
    obs.ee_vel[0] = -.035
    cmd = qp.solve(obs, estimate(), np.zeros(3), CLOSED)
    assert cmd.nogo_barrier_active and cmd.ee_vel_cmd[0] > 0.
    obs.ee_vel[0] *= -1
    assert not qp.solve(obs, estimate(), np.zeros(3), CLOSED).nogo_barrier_active


def test_yield_relief_keeps_pinch_and_reduces_speed_as_tension_falls():
    action = np.r_[PULL, CLOSED]
    controller = StripController(recovery=True)
    obs = observation(xyz=(0., 0., .1204))
    warning = estimate(RegimeEstimate.YIELD_ONSET, force=1.6)
    for t, force in [(0., 1.6), (.08, 1.05), (.12, .8)]:
        cmd = controller(replace(obs, timestamp=t), replace(warning, tension_hat_N=force), action)
        assert cmd.recovery_action is RecoveryAction.COMPLIANT_UNLOAD
        # Unloading keeps the bite, so the one regrasp stays available.
        assert cmd.jaw_pos_cmd == CLOSED and cmd.retry_count == 0
        speed = cmd.ee_vel_cmd[2]
        if t == 0.:
            initial = speed
        elif t == .08:
            assert 0. < speed < initial
        else:
            assert speed == pytest.approx(0.)
    # A brief warning lowers the traction target even after the regime clears.
    resumed = controller(replace(obs, timestamp=.6), estimate(force=1.4), action)
    assert resumed.ee_vel_cmd[2] > 0.
    controller.operator_reset()
    assert controller(obs, estimate(force=1.4), action).ee_vel_cmd[2] < 0.
    bare = StripController(recovery=False)(obs, warning, action)
    assert bare.ee_vel_cmd[2] < 0. and bare.recovery_action is RecoveryAction.TRACK_POLICY


def test_factory_separates_raw_qp_and_task_controls():
    from dvrk_tissue_recovery.bench.integration import controller_factory

    obs = observation(xyz=(0., 0., .1204))
    action = np.array([.006, -.004, -.002, .052])
    assert controller_factory("unconstrained_bc") is None
    raw = controller_factory("raw_bc_cbf")
    assert isinstance(raw.qp, RobustISSfCBFQP) and not isinstance(raw, StripController)
    cmd = raw(obs, estimate(), action)
    np.testing.assert_array_equal(cmd.ee_vel_cmd, action[:3])
    assert cmd.jaw_pos_cmd == action[3]
    assert raw(obs, estimate(force=3.5), action).force_barrier_active
    for method in ("qp_supervisor_direct", "bc_cbf_recovery", "sensorless_cbf_recovery", "dv5_wrist_ft_cbf"):
        full = controller_factory(method)
        assert isinstance(full, StripController) and isinstance(full.supervisor, SafetySupervisor)
        assert full.qp.nogo_reserve_m == raw.qp.nogo_reserve_m
    assert controller_factory("cbf_no_recovery").supervisor is None
    with pytest.raises(ValueError):
        controller_factory("unknown")


def test_reactive_admittance_backs_off_and_regrasps_without_qp():
    from dvrk_tissue_recovery.bench.integration import controller_factory

    controller = controller_factory("reactive_admittance")
    obs = observation(xyz=(0., 0., .1204))
    action = np.r_[PULL, CLOSED]
    assert not hasattr(controller, "qp")
    pull = controller(obs, estimate(force=.6), action)
    backoff = controller(replace(obs, timestamp=.01), estimate(force=1.7), action)
    assert pull.ee_vel_cmd[2] < 0. < backoff.ee_vel_cmd[2]
    assert backoff.solve_time_ms == 0. and not backoff.cbf_active
    slip = controller(replace(obs, timestamp=.02), estimate(RegimeEstimate.SLIP), action)
    assert slip.recovery_action is RecoveryAction.REGRASP and slip.jaw_pos_cmd > CLOSED
    assert controller(replace(obs, timestamp=.42), estimate(), action).jaw_pos_cmd == CLOSED


@pytest.mark.parametrize("method", ["simple_backoff_stop", "sensorless_cbf_recovery"])
def test_identical_boundary_and_protective_release(method):
    from dvrk_tissue_recovery.bench.integration import controller_factory

    control = controller_factory(method)
    assert control.supervisor.occlusion_timeout_s == .90
    action = np.r_[PULL, CLOSED]
    loaded = estimate(force=1., strain=.15)

    def step(t, blind, est=loaded):
        obs = observation(t, xyz=(0., 0., .12), jaw=.14, occluded=blind)
        return control(obs, est, action)

    assert not step(0., False).auto_resume_locked
    assert not step(.1, True).auto_resume_locked
    assert not step(.99, True).auto_resume_locked
    assert not step(1., False).auto_resume_locked  # vision returned right on the boundary
    assert not step(1.1, True).auto_resume_locked
    assert not step(1.99, True).auto_resume_locked
    unload = step(2., True)
    assert unload.auto_resume_locked and unload.release_phase is ReleasePhase.SAFE_UNLOAD
    assert unload.ee_vel_cmd[2] > 0. and unload.jaw_pos_cmd == CLOSED
    release = step(2.01, False, estimate(force=0., strain=0.))
    assert release.auto_resume_locked and release.release_phase is ReleasePhase.SAFE_RELEASE_FREEZE
    assert not release.ee_vel_cmd.any()
    assert step(2.3, False).jaw_pos_cmd == control.supervisor.jaw_open_rad
    control.operator_reset()
    assert not step(2.4, False).auto_resume_locked
