"""Every factorial arm must share one recovery capability at a matched regrasp mode."""
import ast
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from dvrk_tissue_recovery.bench import harness, integration
from dvrk_tissue_recovery.bench.harness import (
    FACTORIAL_ARMS, FACTORIAL_METHODS, REWIND_CALIBRATION_SEEDS, SCENARIOS, SPLIT_SEEDS,
    label_arms, run_case, run_factorial,
)
from dvrk_tissue_recovery.bench.integration import (
    V4_REGRASP_MODES, TissueEnvironment, controller_factory, estimator_factory,
    run_integrated_factorial,
)
from dvrk_tissue_recovery.bench.stats import benchmark_table
from dvrk_tissue_recovery.contracts import (
    CRTKObservation, EstimatorOutput, FaultSpec, RecoveryAction, RegimeEstimate, SafetyTier,
    VisualEdgeObservation,
)
from dvrk_tissue_recovery.control import RecoveryMachinery, ReleasePhase
from dvrk_tissue_recovery.control.recovery import (
    BLACKOUT_TIMEOUT_S, MAX_RETRIES, REGRASP_MODES, REGRASP_PROFILES,
)

HOME, CLOSED, DT = .1204, .038, .01
ACTION = np.array([0., 0., -.02, CLOSED])
ELASTIC, SLIP, YIELD, OPEN_JAW, BLIND = (
    RegimeEstimate.ELASTIC, RegimeEstimate.SLIP, RegimeEstimate.YIELD_ONSET,
    RegimeEstimate.NO_CONTACT, RegimeEstimate.OCCLUDED)
by_mode = pytest.mark.parametrize("mode", REGRASP_MODES)


class ScriptedPolicy:
    """The network interface without training one."""

    def predict_chunk(self, state):
        return np.tile(ACTION, (5, 1))


def sensed(t, *, z=HOME, regime=ELASTIC, force=.6, jaw=.14):
    pose = np.eye(4)
    pose[2, 3] = z
    stretch = max(0., HOME - z)
    blind = regime is BLIND
    contact = regime not in (SLIP, OPEN_JAW)
    obs = CRTKObservation(
        t, np.array([0., 0., z, 0., 0., 0.]), np.zeros(6), np.zeros(6), pose, np.zeros(6),
        jaw, 0., -.06 if contact else 0.,
        VisualEdgeObservation(t, np.zeros(3), np.zeros(3), stretch, occluded=blind))
    est = EstimatorOutput(t, force if contact else 0., .3, stretch / .036, float(regime is SLIP),
                          float(regime is YIELD), regime, contact, K_hat_N_per_m=155.)
    return obs, est


def replay(method, mode, trace):
    """Feed one prescribed sensor trace, so every method sees the same trigger and state."""
    control = controller_factory(method, regrasp_mode=mode)
    return control, [control(*sensed(i * DT, **sample), ACTION) for i, sample in enumerate(trace)]


def pull_then_slip(mode, *, then=()):
    """Load, lose the bite, follow a plausible regrasp path and pull the new bite."""
    n = round(REGRASP_PROFILES[mode].duration_s / DT)
    loading = [dict(z=HOME - .0002 * i) for i in range(20)]
    regrasp = [dict(z=HOME - .004 + .0065 * min(1., i / 25), regime=SLIP if i == 0 else OPEN_JAW,
                    jaw=.24) for i in range(n - 6)]
    closing = [dict(z=HOME + .002) for _ in range(6)]
    hold = [dict(z=HOME + .002 - .0002 * i) for i in range(30)]
    return [*loading, *regrasp, *closing, *hold, *then], len(loading), n


def telemetry(cmd):
    return (cmd.recovery_action, cmd.safety_tier, cmd.retry_count, cmd.auto_resume_locked,
            getattr(cmd, "release_phase", None))


def test_factorial_is_five_methods_by_two_modes():
    assert set(FACTORIAL_METHODS) == {
        "sensorless_cbf_recovery", "simple_backoff_stop", "qp_supervisor_direct",
        "dv5_wrist_ft_cbf", "bc_cbf_recovery"}
    assert REGRASP_MODES == ("staged", "direct") and len(set(FACTORIAL_ARMS)) == 10
    assert set(V4_REGRASP_MODES) == set(FACTORIAL_METHODS)


@by_mode
def test_every_method_carries_the_same_settings(mode):
    names = ("profile", "max_retries", "recovery_time_s", "occlusion_timeout_s", "release_time_s",
             "unload_timeout_s", "release_threshold_N", "jaw_open_rad", "jaw_closed_rad",
             "unload_uses_retry")
    for method in FACTORIAL_METHODS:
        machinery = controller_factory(method, regrasp_mode=mode).supervisor
        assert isinstance(machinery, RecoveryMachinery)
        # The retry, manoeuvre, timer and latch are one implementation, not copies.
        for name in ("decide", "regrasp_motion", "hold", "stop", "blackout_expired", "blind"):
            assert getattr(type(machinery), name) is getattr(RecoveryMachinery, name), (method, name)
        settings = {name: getattr(machinery, name) for name in names}
        assert settings == dict(
            profile=REGRASP_PROFILES[mode], max_retries=1,
            recovery_time_s=REGRASP_PROFILES[mode].duration_s, occlusion_timeout_s=.70,
            release_time_s=.20, unload_timeout_s=.45, release_threshold_N=.25,
            jaw_open_rad=.24, jaw_closed_rad=CLOSED, unload_uses_retry=False), method
    assert MAX_RETRIES == 1 and BLACKOUT_TIMEOUT_S == .70


def test_modes_differ_only_in_the_profile():
    staged, direct = (vars(controller_factory("sensorless_cbf_recovery", regrasp_mode=m).supervisor)
                      for m in REGRASP_MODES)
    assert {k for k in staged if k != "qp" and staged[k] != direct[k]} == {"profile", "recovery_time_s"}
    assert REGRASP_PROFILES["staged"].clearance_m > 0. == REGRASP_PROFILES["direct"].clearance_m


def test_factory_defaults_to_v4_modes_and_rejects_other_combinations():
    for method, mode in V4_REGRASP_MODES.items():
        assert controller_factory(method).supervisor.profile == REGRASP_PROFILES[mode]
        with pytest.raises(ValueError, match="regrasp_mode"):
            controller_factory(method, regrasp_mode="sideways")
    for method in ("unconstrained_bc", "raw_bc_cbf", "reactive_admittance", "cbf_no_recovery"):
        with pytest.raises(ValueError, match="regrasp mode"):
            controller_factory(method, regrasp_mode="staged")
        with pytest.raises(ValueError, match="factorial arm"):
            run_case(method, "nominal", FaultSpec(), None, None, None, controller_factory,
                     regrasp_mode="staged")


@by_mode
def test_same_trigger_gives_the_same_regrasp_hold_and_budget(monkeypatch, mode):
    requests = []
    for name in ("regrasp_motion", "hold"):
        original = getattr(RecoveryMachinery, name)

        def record(self, *args, original=original, name=name):
            result = original(self, *args)
            if result is not None:
                velocity, jaw = result
                axial = velocity if name == "hold" else velocity[2]
                requests[-1].append((name, float(axial), float(jaw)))
            return result

        monkeypatch.setattr(RecoveryMachinery, name, record)

    # A second slip on the new bite finds the budget spent.
    trace, slip, n = pull_then_slip(mode, then=[dict(z=HOME - .004, regime=SLIP)] * 40)
    outcomes = []
    for method in FACTORIAL_METHODS:
        requests.append([])
        control, commands = replay(method, mode, trace)
        outcomes.append([telemetry(c) for c in commands[slip:]])
        regrasps = [i for i, c in enumerate(commands) if c.recovery_action is RecoveryAction.REGRASP]
        # Decimal tick times may round to either side of the end of the manoeuvre.
        assert regrasps == list(range(slip, slip + len(regrasps))), method
        assert len(regrasps) - n in (0, 1)
        assert max(c.retry_count for c in commands) == MAX_RETRIES
        first_stop = next(i for i, c in enumerate(commands) if c.auto_resume_locked)
        assert first_stop == len(trace) - 40
        assert all(c.auto_resume_locked for c in commands[first_stop:])
        assert commands[-1].jaw_pos_cmd == control.supervisor.jaw_open_rad
        # The jaw has no limits of its own, so the request reaches the arm.
        jaws = [c.jaw_pos_cmd for c in commands[slip:first_stop]]
        assert max(jaws) == pytest.approx(.24) and jaws[-1] == CLOSED
    assert all(r == requests[0] for r in requests[1:])
    assert {name for name, *_ in requests[0]} == {"regrasp_motion", "hold"}
    assert all(o == outcomes[0] for o in outcomes[1:])


def test_staged_waits_clear_of_the_recoiled_flap_and_direct_does_not():
    lifts = {}
    for mode in REGRASP_MODES:
        trace, slip, n = pull_then_slip(mode)
        # The free edge springs back to HOME, 4.5 mm above the open jaws.
        trace[slip:slip + n] = [dict(z=HOME - .0045, regime=OPEN_JAW, jaw=.24)] * n
        trace[slip] = dict(z=HOME - .0045, regime=SLIP)
        _, commands = replay("simple_backoff_stop", mode, trace)
        lifts[mode] = commands[slip + 5].ee_vel_cmd[2]
    assert lifts["staged"] == 0. < lifts["direct"]


@by_mode
@pytest.mark.parametrize("method", FACTORIAL_METHODS)
def test_blackout_timer_latch_and_release(method, mode):
    control = controller_factory(method, regrasp_mode=mode)

    def step(t, regime=ELASTIC, force=1., z=HOME - .0054):
        return control(*sensed(t, z=z, regime=regime, force=force), ACTION)

    assert not step(0.).auto_resume_locked
    # One visible sample restarts the timer.
    for t in (.1, .79):
        assert not step(t, BLIND).auto_resume_locked
    assert not step(.8).auto_resume_locked
    for t in (1., 1.69):
        assert not step(t, BLIND).auto_resume_locked
    cmd = step(1.70, BLIND)
    assert telemetry(cmd) == (RecoveryAction.RASE_STOP_RELEASE, SafetyTier.TIER2_RASE_STOP, 0, True,
                              ReleasePhase.SAFE_UNLOAD)
    assert cmd.ee_vel_cmd[2] > 0. and cmd.jaw_pos_cmd == CLOSED
    # Neither vision nor contact unlocks it.
    freeze = step(1.71, force=0.)
    assert freeze.release_phase is ReleasePhase.SAFE_RELEASE_FREEZE and freeze.auto_resume_locked
    for t in (1.81, 1.91, 5.):
        cmd = step(t)
        assert cmd.auto_resume_locked and not cmd.ee_vel_cmd.any()
    assert cmd.jaw_pos_cmd == control.supervisor.jaw_open_rad
    control.operator_reset()
    assert not step(5.1).auto_resume_locked and not step(5.2, SLIP).auto_resume_locked


@by_mode
def test_latched_stop_commands_match_across_methods(mode):
    """The whole unload and release, not only the latch, on one shared trace."""
    blackout = [dict(z=HOME - .0054, regime=BLIND, force=1.)] * 72
    unload = [dict(z=HOME - .0054 + .0004 * i, regime=BLIND, force=1. - .07 * i) for i in range(12)]
    trace = [dict(z=HOME - .0054, force=1.)] * 3 + blackout + unload + [dict(regime=OPEN_JAW)] * 30
    runs = [replay(method, mode, trace)[1] for method in FACTORIAL_METHODS]
    first = next(i for i, c in enumerate(runs[0]) if c.auto_resume_locked)
    assert first == 3 + round(BLACKOUT_TIMEOUT_S / DT)
    phases = [c.release_phase for c in runs[0][first:]]
    assert phases[0] is ReleasePhase.SAFE_UNLOAD and phases[-1] is ReleasePhase.SAFE_RELEASE_FREEZE
    for commands in runs[1:]:
        for a, b in zip(runs[0][first:], commands[first:], strict=True):
            assert telemetry(a) == telemetry(b)
            np.testing.assert_array_equal(a.ee_vel_cmd, b.ee_vel_cmd)
        # The scripted and reactive approaches may close to different angles
        # before the stop, but the release starts and ends identically here.
            assert a.jaw_pos_cmd == b.jaw_pos_cmd
        assert not commands[first - 1].auto_resume_locked


@by_mode
@pytest.mark.parametrize("method", FACTORIAL_METHODS)
def test_an_unload_never_spends_the_regrasp_budget(method, mode):
    control = controller_factory(method, regrasp_mode=mode)
    z = HOME - .004
    for i in range(200):
        cmd = control(*sensed(i * DT, z=z, regime=YIELD, force=1.6), ACTION)
        assert cmd.retry_count == 0 and not cmd.auto_resume_locked
        assert cmd.jaw_pos_cmd == CLOSED and cmd.ee_vel_cmd[2] > 0.
    cmd = control(*sensed(2., z=z, regime=SLIP), ACTION)
    assert cmd.recovery_action is RecoveryAction.REGRASP and cmd.retry_count == 1
    # A yield warning aborts the manoeuvre, and the next slip is one too many.
    cmd = control(*sensed(2.01, z=z, regime=YIELD, force=1.6), ACTION)
    assert cmd.recovery_action is RecoveryAction.COMPLIANT_UNLOAD and cmd.jaw_pos_cmd == CLOSED
    assert control(*sensed(2.02, z=z, regime=SLIP), ACTION).auto_resume_locked


@by_mode
@pytest.mark.parametrize("method", FACTORIAL_METHODS)
def test_regrasp_without_contact_stops(method, mode):
    control = controller_factory(method, regrasp_mode=mode)
    control(*sensed(0.), ACTION)
    duration = REGRASP_PROFILES[mode].duration_s
    assert not control(*sensed(.1, regime=SLIP), ACTION).auto_resume_locked
    assert not control(*sensed(.1 + duration - DT, regime=OPEN_JAW), ACTION).auto_resume_locked
    assert control(*sensed(.1 + duration + DT, regime=OPEN_JAW), ACTION).auto_resume_locked


@pytest.mark.parametrize("method", FACTORIAL_METHODS)
def test_invalid_samples_and_backward_time_latch_every_method(method):
    control = controller_factory(method, regrasp_mode="staged")
    obs, est = sensed(0.)
    control(obs, est, ACTION)
    assert control(replace(obs, timestamp=DT), replace(est, tension_hat_N=np.nan),
                   ACTION).auto_resume_locked
    control.operator_reset()
    control(replace(obs, timestamp=1.), est, ACTION)
    cmd = control(replace(obs, timestamp=.5), est, ACTION)
    assert cmd.auto_resume_locked and not cmd.ee_vel_cmd.any()
    control.operator_reset()
    assert control(obs, est, ACTION, unrecoverable_fault=True).auto_resume_locked


@by_mode
def test_backoff_keeps_its_vessel_detour_through_the_regrasp(mode):
    # Recentering beside the vessel put the tip in the no-go zone in the staged
    # mode, which would handicap the baseline rather than match it.
    trace, slip, _ = pull_then_slip(mode)
    _, commands = replay("simple_backoff_stop", mode, trace)
    for sample, cmd in list(zip(trace, commands, strict=True))[slip:]:
        detour = .00125 * np.exp(-((sample["z"] - .1124) / .0035)**2)
        assert cmd.ee_vel_cmd[0] == pytest.approx(30. * detour)


def test_force_backoff_still_reverses_the_shared_hold():
    trace, *_ = pull_then_slip("staged", then=[dict(z=HOME + .002 - .0054, force=2.4)])
    _, commands = replay("simple_backoff_stop", "staged", trace)
    # The hold is at its goal. The method's own 10 mm/s per N relief remains.
    assert commands[-1].ee_vel_cmd[2] == pytest.approx(.010)
    assert commands[-1].recovery_action is RecoveryAction.COMPLIANT_UNLOAD


@by_mode
@pytest.mark.parametrize("method", FACTORIAL_METHODS)
def test_every_arm_runs_on_the_plant(method, mode):
    rows = run_factorial(lambda fault, *, oracle: TissueEnvironment(fault, .06, oracle=oracle),
                         estimator_factory, controller_factory, ScriptedPolicy(),
                         [("nominal", FaultSpec(seed=0))], methods=[method], regrasp_modes=[mode])
    row, = rows
    assert (row.method, row.extra["regrasp_mode"], row.steps) == (method, mode, 6)
    assert row.extra["perception_mode"] == ("oracle_dv5" if method == "dv5_wrist_ft_cbf"
                                            else "fused_sensorless")
    assert row.extra["qp_failures"] == row.extra["nan_count"] == 0


def test_factorial_crosses_cases_with_arms_and_tabulates(monkeypatch):
    seen = []

    def case(method, scenario, fault, *args, regrasp_mode, **kwargs):
        seen.append((scenario, fault.seed, method, regrasp_mode))
        row = harness.EpisodeMetrics(
            method, fault.seed, scenario, True, False, 0., 1., 1., False, False, False, False, False,
            False, 1, 0., 0., 0., dict(requires_stop=False, regrasp_mode=regrasp_mode))
        return row

    monkeypatch.setattr(harness, "run_case", case)
    rows = run_integrated_factorial(2, policy=ScriptedPolicy())
    assert len(rows) == 2 * len(SCENARIOS) * 10 and len(set(seen)) == len(seen)
    assert [arm[2:] for arm in seen[:10]] == list(FACTORIAL_ARMS)
    # Unlabelled arms collide in the statistics rather than being pooled silently.
    with pytest.raises(ValueError, match="Duplicate"):
        benchmark_table(rows)
    table = benchmark_table(label_arms(rows))
    assert {r["method"] for r in table} == {f"{m}/{mode}" for m, mode in FACTORIAL_ARMS}
    assert all(r["episodes"] == 2 for r in table)
    subset = run_integrated_factorial(1, policy=ScriptedPolicy(), scenarios=("wet_slip",),
                                      methods=("simple_backoff_stop",))
    assert [(e.scenario, e.extra["regrasp_mode"]) for e in subset] == [
        ("wet_slip", "staged"), ("wet_slip", "direct")]
    for bad in (dict(methods=["reactive_admittance"]), dict(regrasp_modes=["none"]),
                dict(methods=["simple_backoff_stop"] * 2), dict(methods=[])):
        with pytest.raises(ValueError, match="distinct factorial"):
            run_integrated_factorial(1, policy=ScriptedPolicy(), **bad)


def test_rewind_calibration_stays_off_every_split(monkeypatch):
    v5 = [range(4000, 4060), range(4500, 4520), range(8000, 8120), range(9000, 9060)]
    v4 = [range(start, start + n) for split in SPLIT_SEEDS.values() for start, n in split.values()]
    retired = [range(2000, 2160), range(6000, 6080)]
    assert REWIND_CALIBRATION_SEEDS == range(100, 103)
    for block in (*v4, *v5, *retired):
        assert set(REWIND_CALIBRATION_SEEDS).isdisjoint(block)

    used = []

    class Recorder:
        def __init__(self):
            self.evaluator = self
            self.completed = True

        def reset(self, *, seed):
            used.append(seed)
            return sensed(0.)[0]

        def step_cartesian_velocity(self, velocity, jaw):
            return sensed(0.)[0]

        def close(self):
            pass

    monkeypatch.setattr("dvrk_tissue_recovery.sim.DVRKTissueEnv", Recorder)
    assert harness.calibrate_rewind(ScriptedPolicy()) == 0.
    assert used == list(REWIND_CALIBRATION_SEEDS)
    # No helper may name a held-out v5 seed until the frozen run is wired up.
    for path in sorted(Path(harness.__file__).parents[1].rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Constant) and type(node.value) is int:
                assert node.value not in range(8000, 8120), (path, node.lineno)
                assert node.value not in range(9000, 9060), (path, node.lineno)


@pytest.mark.slow
@by_mode
def test_matched_arms_on_a_physical_slip(mode):
    """Closed loop on a burned v4 dev seed. The twin controllers must replay exactly."""
    rows = {e.method: e for e in run_integrated_factorial(
        1, 1001, scenarios=("wet_slip",), regrasp_modes=(mode,), plant_model="matched",
        observer_mode="legacy")}
    assert set(rows) == set(FACTORIAL_METHODS)
    for e in rows.values():
        assert e.slip_occurred and e.extra["retries"] == MAX_RETRIES
        assert e.extra["qp_failures"] == 0 and not e.plastic_yield_violated and not e.nogo_violated
        assert e.completed != e.rase_escalated
    twins = [asdict(rows[m]) for m in ("sensorless_cbf_recovery", "qp_supervisor_direct")]
    for row in twins:
        for key in ("method", "wall_time_s", "median_qp_ms"):
            row.pop(key)
    assert twins[0] == twins[1]
