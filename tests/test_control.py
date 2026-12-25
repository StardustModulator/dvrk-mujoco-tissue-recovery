"""Controller checks using only the public sensor/estimator contracts."""
from dataclasses import replace
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

import numpy as np
import pytest

from dvrk_tissue_recovery import control
from dvrk_tissue_recovery.contracts import (
    CBFCommand, CRTKObservation, EstimatorOutput, RecoveryAction, RegimeEstimate,
    SafetyTier, VisualEdgeObservation,
)
from dvrk_tissue_recovery.control import (
    CBFNoRecoveryController, CylinderFixture, FullSafetyRecoveryController,
    PlaneFixture, RewindILController, RobustISSfCBFQP, SafetySupervisor,
    SphereFixture, UnconstrainedController,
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
        cmd = qp.solve(obs, est, nominal, CLOSED, K_eff=k)
        elapsed_ms.append((perf_counter_ns() - start) * 1e-6)

        assert cmd.qp_status == "optimal"
        u = cmd.ee_vel_cmd
        assert np.isfinite([*u, cmd.jaw_pos_cmd, cmd.slack_used, cmd.h_force, cmd.h_strain,
                            cmd.h_nogo, cmd.solve_time_ms]).all()
        assert cmd.solve_time_ms > 0 and cmd.slack_used >= 0
        assert np.max(abs(u)) <= qp.v_max
        axial = qp.pull_axis @ u
        assert axial <= qp.alpha_strain * qp.rest_length_m * cmd.h_strain + 1e-10
        assert k * axial + qp.issf_gain * k**2 <= qp.alpha_force * cmd.h_force + cmd.slack_used + 1e-10
        for fixture in fixtures:
            h, n = fixture.barrier(pos)
            assert n @ u >= -qp.alpha_nogo * h - 1e-10

    print(f"Median over 500 QP calls: {median(elapsed_ms):.4f} ms")
    assert median(elapsed_ms) < 1.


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


def test_ablation_policies():
    obs, est = observation(), estimate(RegimeEstimate.SLIP, force=0.025)
    straight = UnconstrainedController().step(obs, est, 5 * PULL, 0.1)
    np.testing.assert_array_equal(straight.ee_vel_cmd, 5 * PULL)
    assert straight.jaw_pos_cmd == 0.1 and not straight.cbf_active
    rewind = RewindILController(rewind_steps=2)
    for i in (1, 2, 3):
        rewind.step(obs, estimate(), i * PULL, i * 0.04)
    for i in (3, 2):
        reverse = rewind.step(obs, est, PULL, CLOSED)
        np.testing.assert_array_equal(reverse.ee_vel_cmd, -i * PULL)
        assert reverse.jaw_pos_cmd == i * 0.04 and not reverse.cbf_active
    np.testing.assert_array_equal(rewind.step(obs, est, PULL, CLOSED).ee_vel_cmd, np.zeros(3))
    filtered = CBFNoRecoveryController().step(obs, est, PULL, CLOSED)
    assert filtered.cbf_active and filtered.safety_tier is SafetyTier.NOMINAL
    full = FullSafetyRecoveryController().step(obs, est, PULL, CLOSED)
    assert full.recovery_action is RecoveryAction.REGRASP
    assert all(isinstance(cmd, CBFCommand) for cmd in (straight, reverse, filtered, full))
