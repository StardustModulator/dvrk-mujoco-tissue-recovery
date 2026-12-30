"""Every factorial arm must share one recovery capability at a matched regrasp mode."""
import ast
from dataclasses import asdict, fields, replace
from functools import partial
import inspect
from pathlib import Path

import numpy as np
import pytest

from dvrk_tissue_recovery.bench import harness, integration, sweep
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
from dvrk_tissue_recovery.control import recovery as recovery_module
from dvrk_tissue_recovery.control.recovery import (
    BLACKOUT_TIMEOUT_S, MAX_RETRIES, MIN_LOAD_N, RECOVERY_STRATEGIES, REGRASP_MODES,
    REGRASP_PROFILES, STRATEGY_PROFILES, UNLOADED_LIMIT, RecoverySelector,
)
from dvrk_tissue_recovery.sim.faults import BenchmarkFault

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
        # A held edge stays seated in the blades, 6 mm above the tip.
        VisualEdgeObservation(t, np.array([0., 0., z + .006]), np.zeros(3), stretch, occluded=blind))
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
            recovery_time_s=REGRASP_PROFILES[mode].duration_s, occlusion_timeout_s=.90,
            release_time_s=.20, unload_timeout_s=.45, release_threshold_N=.25,
            jaw_open_rad=.24, jaw_closed_rad=CLOSED, unload_uses_retry=False), method
    assert MAX_RETRIES == 1 and BLACKOUT_TIMEOUT_S == .90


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
    for t in (.1, .99):
        assert not step(t, BLIND).auto_resume_locked
    assert not step(1.).auto_resume_locked
    for t in (1.1, 1.99):
        assert not step(t, BLIND).auto_resume_locked
    cmd = step(2., BLIND)
    assert telemetry(cmd) == (RecoveryAction.RASE_STOP_RELEASE, SafetyTier.TIER2_RASE_STOP, 0, True,
                              ReleasePhase.SAFE_UNLOAD)
    assert cmd.ee_vel_cmd[2] > 0. and cmd.jaw_pos_cmd == CLOSED
    # Neither vision nor contact unlocks it.
    freeze = step(2.01, force=0.)
    assert freeze.release_phase is ReleasePhase.SAFE_RELEASE_FREEZE and freeze.auto_resume_locked
    for t in (2.11, 2.21, 5.):
        cmd = step(t)
        assert cmd.auto_resume_locked and not cmd.ee_vel_cmd.any()
    assert cmd.jaw_pos_cmd == control.supervisor.jaw_open_rad
    control.operator_reset()
    assert not step(5.1).auto_resume_locked and not step(5.2, SLIP).auto_resume_locked


@by_mode
def test_latched_stop_commands_match_across_methods(mode):
    """The whole unload and release, not only the latch, on one shared trace."""
    blackout = [dict(z=HOME - .0054, regime=BLIND, force=1.)] * (round(BLACKOUT_TIMEOUT_S / DT) + 2)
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
    seen, settings = [], []

    def case(method, scenario, fault, *args, regrasp_mode, **kwargs):
        seen.append((scenario, fault.seed, method, regrasp_mode))
        settings.append(kwargs)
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
    chosen = dict(registration_mode="rgb_online", recovery_selector=True, retry_budget=2)
    run_integrated_factorial(1, policy=ScriptedPolicy(), scenarios=("wet_slip",),
                             methods=("sensorless_cbf_recovery",), regrasp_modes=("staged",), **chosen)
    assert {name: settings[-1][name] for name in chosen} == chosen
    for bad in (dict(methods=["reactive_admittance"]), dict(regrasp_modes=["none"]),
                dict(methods=["simple_backoff_stop"] * 2), dict(methods=[])):
        with pytest.raises(ValueError, match="distinct factorial"):
            run_integrated_factorial(1, policy=ScriptedPolicy(), **bad)


# --- The closed-loop selector.

DURATION = REGRASP_PROFILES["staged"].duration_s


def lost(t, *, z=HOME - .004, light=False, force=.9, y=0.):
    """The sample at which a bite is lost, partly (light) or completely (abrupt)."""
    obs, est = sensed(t, z=z, regime=SLIP, jaw=.135 if light else .05)
    obs.ee_pose[1, 3] = y
    recoil = .002 if light else .004
    edge = replace(obs.visual_edge, stretch_m=max(0., HOME - z - recoil),
                   edge_pos_m=np.array([0., 0., z + .006 + recoil]),
                   edge_vel_mps=np.array([0., 0., .06 if light else .20]))
    return (replace(obs, visual_edge=edge),
            replace(est, contact_detected=light, tension_hat_N=.6 * force if light else 0.))


def carried(selector, force=.9):
    """A bite that loaded to `force` before it was lost."""
    for i in range(5):
        selector.observe(*sensed(i * DT, z=HOME - .001 * i, force=force * (i + 1) / 5))


def lose(selector, *, force=.9, **kwargs):
    if force:
        carried(selector, force)
    sample = lost(.05, force=force, **kwargs)
    selector.observe(*sample)
    return selector.choose(*sample)


ABRUPT, LIGHT = {}, dict(light=True)


@pytest.mark.parametrize("losses,expected", [
    ([ABRUPT], ["retry"]),
    ([LIGHT], ["deeper_bite"]),
    ([ABRUPT, LIGHT], ["retry", "deeper_bite"]),
    ([ABRUPT, ABRUPT], ["retry", "shift_site"]),
    ([LIGHT, LIGHT], ["deeper_bite", "shift_site"]),
    ([LIGHT, ABRUPT], ["deeper_bite", "shift_site"]),
    ([ABRUPT, ABRUPT, ABRUPT], ["retry", "shift_site", "deeper_bite"]),
    ([ABRUPT, LIGHT, LIGHT, LIGHT], ["retry", "deeper_bite", "shift_site", "deeper_bite"]),
])
def test_selector_picks_the_next_bite_from_the_last_outcome(losses, expected):
    selector = RecoverySelector(3.5)
    assert [lose(selector, **loss) for loss in losses] == expected
    # The record names the bite that was lost, not the one chosen next.
    assert [o.strategy for o in selector.history] == [None, *expected[:-1]]
    assert [o.light for o in selector.history] == [bool(loss) for loss in losses]
    selector.reset()
    assert selector.history == [] and lose(selector) == "retry"


def test_selector_reaches_deeper_after_closing_on_nothing():
    selector = RecoverySelector(3.5)
    assert lose(selector) == "retry"
    empty = sensed(1., regime=OPEN_JAW, jaw=.04)
    selector.observe(*empty)
    assert selector.choose(*empty) == "deeper_bite"


def test_selector_measures_the_lost_bite():
    selector = RecoverySelector(3.5)
    lose(selector, force=1.2, light=True)
    outcome, = selector.history
    assert outcome.force_before_N == pytest.approx(1.2)
    assert outcome.force_after_N == pytest.approx(.72)
    assert outcome.slip_rate_mps == pytest.approx(.06) and outcome.contact
    assert outcome.recoil_m == pytest.approx(.002)
    assert outcome.jaw_closure_rad == pytest.approx(.005)
    # Each signal alone turns the same loss into an abrupt one.
    for change in (dict(slip_rate_mps=.2), dict(recoil_m=.006), dict(jaw_closure_rad=.06),
                   dict(contact=False)):
        assert outcome.light and not replace(outcome, **change).light


def test_selector_gives_up_on_overload_or_repeatedly_unloaded_bites():
    selector = RecoverySelector(3.5)
    # One high sample is not a persistent overload, nor is the uncertain part of any.
    for force, samples, stops in ((4., 1, False), (4., 10, False), (4., 11, True), (3.8, 40, False)):
        selector.reset()
        carried(selector)
        for i in range(samples):
            obs, est = lost(.05 + i * DT, light=True)
            est = replace(est, tension_hat_N=force, tension_uncertainty_N=.4)
            selector.observe(obs, est)
        assert (selector.choose(obs, est) is None) == stops, (force, samples)

    assert UNLOADED_LIMIT == 2
    empty = sensed(1., regime=OPEN_JAW, jaw=.04)
    selector.reset()
    # The original bite does not count, since it was never a recovery attempt.
    assert [selector.choose(*empty) for _ in range(3)] == ["retry", "deeper_bite", None]
    # One bite that carries load restarts the count.
    selector.reset()
    assert None not in [bite() for bite in (partial(lose, selector), partial(selector.choose, *empty)) * 3]
    # A low reading is no proof while its upper end could be a useful load. That
    # includes a bite that slips as it closes, before it was ever observed.
    selector.reset()
    assert None not in [lose(selector, force=.5 * MIN_LOAD_N) for _ in range(5)]
    assert None not in [selector.choose(*lost(.05, light=True, force=.1)) for _ in range(4)]
    assert selector.history[-1].force_bound_N == pytest.approx(.06 + .3)


def test_unload_by_the_controller_is_not_a_recoil():
    selector = RecoverySelector(3.5)
    # Pull 7 mm, give back 3 mm under command, then slip by 2 mm.
    for i, z in enumerate((HOME - .007, HOME - .0055, HOME - .004)):
        selector.observe(*sensed(i * DT, z=z))
    sample = lost(3 * DT, light=True)
    selector.observe(*sample)
    assert selector.choose(*sample) == "deeper_bite"
    assert selector.history[0].recoil_m == pytest.approx(.002)


def selecting(method, budget):
    return controller_factory(method, regrasp_mode="staged", recovery_selector=True,
                              retry_budget=budget)


def drive(control, losses, *, tail=30):
    """Lose one bite after another, each once the previous regrasp has ended."""
    commands, t = [], 0.

    def tick(sample):
        nonlocal t
        commands.append(control(*sample, ACTION))
        t += DT

    for loss in losses:
        for i in range(12):
            tick(sensed(t, z=HOME - .0003 * i, force=.9 * (i + 1) / 12))
        tick(lost(t, **loss))
        for i in range(round(DURATION / DT) - 6):
            tick(sensed(t, z=HOME + .001, regime=OPEN_JAW, jaw=.24))
        for _ in range(8):
            tick(sensed(t, z=HOME + .002, force=.2))
    for i in range(tail):
        tick(sensed(t, z=HOME + .002 - .0001 * i))
    return commands


def picked(commands):
    """Strategies in the order in which attempts started."""
    found, count = [], 0
    for cmd in commands:
        if cmd.retry_count > count:
            found.append(cmd.recovery_strategy)
            count = cmd.retry_count
    return found


@pytest.mark.parametrize("budget", [1, 2, 3])
@pytest.mark.parametrize("method", FACTORIAL_METHODS)
def test_every_method_selects_until_the_shared_budget_is_spent(method, budget):
    control = selecting(method, budget)
    commands = drive(control, [ABRUPT, LIGHT, LIGHT, LIGHT][:budget + 1])
    assert picked(commands) == ["retry", "deeper_bite", "shift_site"][:budget]
    stop = next(i for i, c in enumerate(commands) if c.auto_resume_locked)
    # The loss after the last attempt latches at once, and stays latched.
    assert stop == (budget + 1) * (13 + round(DURATION / DT) + 2) - (round(DURATION / DT) + 3)
    assert all(c.auto_resume_locked and c.safety_tier is SafetyTier.TIER2_RASE_STOP
               for c in commands[stop:])
    assert max(c.retry_count for c in commands) == budget
    assert commands[-1].jaw_pos_cmd == control.supervisor.jaw_open_rad
    # A success inside the budget does not stop.
    kept = drive(selecting(method, budget), [ABRUPT, LIGHT, LIGHT][:budget])
    assert not any(c.auto_resume_locked for c in kept)
    control.operator_reset()
    machinery = control.supervisor
    assert machinery.site_offset_m == 0. and machinery.strategy == ""
    assert machinery.profile == REGRASP_PROFILES["staged"] and machinery.selector.history == []


def test_unrecoverable_slip_stops_before_the_budget_is_spent():
    control = selecting("sensorless_cbf_recovery", 5)
    machinery, t = control.supervisor, 0.
    machinery.selector.choose = lambda obs, est: None
    assert not control(*sensed(t), ACTION).auto_resume_locked
    cmd = control(*lost(DT), ACTION)
    assert cmd.auto_resume_locked and cmd.retry_count == 0


@pytest.mark.parametrize("budget", [1, 2, 3])
def test_selector_changes_only_the_bite(budget):
    """Same budget, timers, hold and stop as the fixed staged regrasp."""
    for method in FACTORIAL_METHODS:
        fixed, chosen = (vars(controller_factory(
            method, regrasp_mode="staged", recovery_selector=on, retry_budget=budget).supervisor)
            for on in (False, True))
        assert fixed["max_retries"] == chosen["max_retries"] == budget
        assert {k for k in fixed if k != "qp" and fixed[k] != chosen[k]} == {"selector"}, method
    assert tuple(STRATEGY_PROFILES) == RECOVERY_STRATEGIES
    staged = REGRASP_PROFILES["staged"]
    changed = {name: {f.name for f in fields(staged)
                      if getattr(profile, f.name) != getattr(staged, f.name)}
               for name, profile in STRATEGY_PROFILES.items()}
    assert changed == {"retry": set(), "deeper_bite": {"depth_m", "clearance_m"},
                       "shift_site": {"offset_m"}}
    deeper = STRATEGY_PROFILES["deeper_bite"]
    assert deeper.depth_m > staged.depth_m and deeper.clearance_m > staged.clearance_m


@pytest.mark.parametrize("method", FACTORIAL_METHODS)
def test_selected_retry_is_exactly_the_fixed_regrasp(method):
    """H3 may differ only where the selector picks another bite."""
    runs = [drive(control, [ABRUPT]) for control in (
        controller_factory(method, regrasp_mode="staged"), selecting(method, MAX_RETRIES))]
    assert picked(runs[1]) == ["retry"]
    for a, b in zip(*runs, strict=True):
        np.testing.assert_array_equal(a.ee_vel_cmd, b.ee_vel_cmd)
        assert telemetry(a) == telemetry(b) and a.jaw_pos_cmd == b.jaw_pos_cmd


def test_deeper_bite_reaches_further_than_the_fixed_regrasp():
    lifts = {}
    for name, loss in dict(retry=ABRUPT, deeper_bite=LIGHT).items():
        control = selecting("simple_backoff_stop", 1)
        control(*sensed(0.), ACTION)
        control(*lost(DT, **loss), ACTION)
        assert control.supervisor.strategy == name
        # Late in the approach, 1 mm short of the standard depth and then at it.
        lifts[name] = [control(*sensed(DT + .4 + i * DT, z=HOME + z, regime=OPEN_JAW, jaw=.24),
                               ACTION).ee_vel_cmd[2] for i, z in enumerate((.001, .002, .003))]
    assert lifts["retry"][1] == pytest.approx(0., abs=1e-12) and lifts["retry"][2] < 0.
    assert lifts["deeper_bite"][1] > .01 and lifts["deeper_bite"][2] == pytest.approx(0., abs=1e-12)


@pytest.mark.parametrize("method", FACTORIAL_METHODS)
def test_shifted_site_moves_along_the_vessel_with_open_jaws(method):
    control = selecting(method, 4)
    machinery = control.supervisor
    offset = STRATEGY_PROFILES["shift_site"].offset_m
    drive(control, [ABRUPT], tail=0)
    start, drift = 5., .0004

    def at(t, y, **sample):
        obs, est = sensed(start + t, **sample)
        obs.ee_pose[1, 3] = y
        return control(obs, est, ACTION)

    control(*lost(start, y=drift), ACTION)
    assert machinery.strategy == "shift_site" and machinery.site_offset_m == 0.
    # Only the usual alignment while the blades may still touch tissue.
    opening = at(.05, drift, regime=OPEN_JAW, jaw=.12)
    assert -.01 < opening.ee_vel_cmd[1] < 0. == machinery.site_offset_m
    # Then away from the side it had drifted to, and only parallel to the vessel.
    at(.10, drift, regime=OPEN_JAW, jaw=.24)
    moving = at(.11, drift, regime=OPEN_JAW, jaw=.24)
    assert machinery.site_offset_m == -offset and moving.ee_vel_cmd[1] < -.03
    assert moving.ee_vel_cmd[0] == pytest.approx(opening.ee_vel_cmd[0], abs=1e-9)
    # The new site is kept for the hold, and the next shift goes to the other side.
    for t in (1.8, 1.9):
        held = at(t, -offset, z=HOME + .001)
    assert held.ee_vel_cmd[1] == pytest.approx(0., abs=1e-9)
    machinery.selector.strategy = "deeper_bite"
    control(*lost(start + 2., y=-offset), ACTION)
    assert machinery._next_site == offset


@pytest.mark.parametrize("method", FACTORIAL_METHODS)
def test_one_force_spike_does_not_cost_the_retry(method):
    """Both arms of H3 answer it with a regrasp."""
    for on in (False, True):
        control = controller_factory(method, regrasp_mode="staged", recovery_selector=on)
        for i in range(20):
            control(*sensed(i * DT, z=HOME - .0002 * i, force=.045 * i), ACTION)
        obs, est = lost(.20, light=True)
        cmd = control(obs, replace(est, tension_hat_N=4., tension_uncertainty_N=.4), ACTION)
        assert cmd.recovery_action is RecoveryAction.REGRASP and cmd.retry_count == 1


@pytest.mark.parametrize("speed,expected", [(.06, "deeper_bite"), (.20, "shift_site")])
@pytest.mark.parametrize("method", FACTORIAL_METHODS)
def test_slip_on_the_tick_that_ends_a_regrasp_is_measured(method, speed, expected):
    control = selecting(method, 2)
    control(*sensed(0.), ACTION)
    control(*lost(DT), ACTION)
    for i in range(1, round(DURATION / DT)):
        control(*sensed(DT + i * DT, regime=OPEN_JAW, jaw=.24), ACTION)
    obs, est = lost(DT + DURATION, light=True)
    edge = replace(obs.visual_edge, edge_vel_mps=np.array([0., 0., speed]))
    cmd = control(replace(obs, visual_edge=edge), est, ACTION)
    assert cmd.retry_count == 2 and cmd.recovery_strategy == expected
    assert control.supervisor.selector.history[-1].slip_rate_mps == pytest.approx(speed)


@pytest.mark.parametrize("method", FACTORIAL_METHODS)
def test_closing_the_blades_is_not_taken_for_a_lost_bite(method):
    """The regrasp itself closes the jaw, often with contact already reported."""
    control = selecting(method, 2)
    control(*sensed(0.), ACTION)
    control(*lost(DT), ACTION)
    steps = round(DURATION / DT)
    for i in range(1, steps):
        jaw = float(np.interp(i / steps, (.60, .87), (.24, .14)))
        control(*sensed(DT + i * DT, z=HOME + .002, jaw=jaw,
                        regime=RegimeEstimate.ELASTIC if jaw <= .20 else OPEN_JAW), ACTION)
    for i in range(12):
        control(*sensed(DT + DURATION + i * DT, z=HOME + .002 - .0003 * i, jaw=.14), ACTION)
    cmd = control(*lost(DT + DURATION + 12 * DT, light=True), ACTION)
    assert cmd.recovery_strategy == "deeper_bite"
    assert control.supervisor.selector.history[-1].jaw_closure_rad == pytest.approx(.005)


def test_aborted_shift_does_not_leak_into_the_next_bite():
    control = selecting("simple_backoff_stop", 4)
    machinery = control.supervisor
    drive(control, [ABRUPT], tail=0)
    control(*lost(5.), ACTION)
    assert machinery.strategy == "shift_site"
    # The yield warning comes before the jaws are open, so the site never moved.
    control(*sensed(5.05, regime=RegimeEstimate.YIELD_ONSET), ACTION)
    machinery.selector.choose = lambda obs, est: "deeper_bite"
    control(*lost(5.1), ACTION)
    for i in range(1, 30):
        control(*sensed(5.1 + i * DT, regime=OPEN_JAW, jaw=.24), ACTION)
    assert machinery.site_offset_m == 0.


class Contract:
    """Expose only the declared sensor fields, and none that carries simulator truth."""

    TRUTH = {"oracle_tension_N", "oracle_vessel_center_m"}

    def __init__(self, value, log):
        self.__dict__.update(_value=value, _log=log)

    def __getattr__(self, name):
        value = self._value
        assert name in {f.name for f in fields(value)}, f"undeclared field {name}"
        assert name not in self.TRUTH, f"simulator truth {name}"
        self._log.add(name)
        result = getattr(value, name)
        return Contract(result, self._log) if isinstance(result, VisualEdgeObservation) else result


def test_selector_reads_only_sensor_and_estimator_contracts():
    assert list(inspect.signature(RecoverySelector.choose).parameters) == ["self", "obs", "est"]
    assert list(inspect.signature(RecoverySelector.observe).parameters) == ["self", "obs", "est"]
    used, selector = set(), RecoverySelector(3.5)
    for light in (False, True, True, False):
        samples = [sensed(i * DT, z=HOME - .001 * i) for i in range(5)] + [lost(.05, light=light)]
        for obs, est in samples:
            # Truth is present in the sample, so a read would succeed without the guard.
            obs = replace(obs, oracle_tension_N=1., oracle_vessel_center_m=np.zeros(3))
            wrapped = Contract(obs, used), Contract(est, used)
            selector.observe(*wrapped)
        assert selector.choose(*wrapped) in RECOVERY_STRATEGIES
    assert {"tension_hat_N", "contact_detected", "jaw_pos", "edge_pos_m", "edge_vel_mps"} <= used
    # Nor does the module name a fault, a friction value or a scorer.
    names = {n.attr if isinstance(n, ast.Attribute) else n.id
             for n in ast.walk(ast.parse(Path(recovery_module.__file__).read_text()))
             if isinstance(n, (ast.Attribute, ast.Name))}
    assert names.isdisjoint({"wet_slip_mu", "wet_slip", "slip_occurred", "traction_N", "evaluator",
                             "requires_stop", "fault", "flex_friction", *Contract.TRUTH})


def test_harness_runs_both_arms_of_the_selector_comparison(monkeypatch):
    def episode(**settings):
        return run_factorial(lambda fault, *, oracle: TissueEnvironment(fault, .06, oracle=oracle),
                             estimator_factory, controller_factory, ScriptedPolicy(),
                             [("nominal", FaultSpec(seed=0))], methods=["sensorless_cbf_recovery"],
                             regrasp_modes=["staged"], **settings)[0]

    for selector in (False, True):
        extra = episode(recovery_selector=selector, retry_budget=2).extra
        assert (extra["recovery_selector"], extra["retry_budget"]) == (selector, 2)
    default = episode()
    assert (default.extra["recovery_selector"], default.extra["retry_budget"]) == (False, MAX_RETRIES)
    # Each arm has its own name, and a v4 sweep accepts only the default one.
    for row, label in ((default, ""), (episode(recovery_selector=True), "/selector"),
                       (episode(retry_budget=2), "/budget_2")):
        assert harness.label_arms([row])[0].method == f"{row.method}/staged{label}"
        assert sweep._matches(row, "nominal", BenchmarkFault(seed=0), row.method) == (not label)
    for bad, message in ((dict(regrasp_mode="direct"), "staged"), (dict(), "regrasp_mode")):
        with pytest.raises(ValueError, match=message):
            run_case("sensorless_cbf_recovery", "nominal", FaultSpec(), None, None, None,
                     controller_factory, recovery_selector=True, **bad)
    with pytest.raises(ValueError, match="staged"):
        controller_factory("sensorless_cbf_recovery", regrasp_mode="direct", recovery_selector=True)
    for method in ("reactive_admittance", "cbf_no_recovery", "raw_bc_cbf"):
        with pytest.raises(ValueError, match="recovery machinery"):
            controller_factory(method, recovery_selector=True)

    # Each attempt is reported once, in order.
    def controller(obs, est, action, count=[0]):
        count[0] += 1
        n = min(2, count[0] // 2)
        return replace(control(obs, est, action), retry_count=n,
                       recovery_strategy=("", "deeper_bite", "shift_site")[n])

    control = controller_factory("sensorless_cbf_recovery", regrasp_mode="staged")
    adapter = TissueEnvironment(FaultSpec(seed=0), .06)
    try:
        result = harness.run_episode("sensorless_cbf_recovery", "nominal", FaultSpec(seed=0), None,
                                     adapter, estimator_factory(), controller)
    finally:
        adapter.close()
    assert result.extra["recovery_strategies"] == "deeper_bite,shift_site"


@pytest.mark.slow
def test_selector_against_the_fixed_regrasp_on_a_physical_slip():
    """Closed loop on a v5 development seed, at one shared retry."""
    fault = FaultSpec(seed=4002, wet_slip=True, wet_slip_time_s=.70, wet_slip_mu=.105)
    for selector in (False, True):
        row = run_case("sensorless_cbf_recovery", "wet_slip", fault, None,
                       partial(TissueEnvironment, plant_model="mismatched"),
                       partial(estimator_factory, observer_mode="calibrated"), controller_factory,
                       regrasp_mode="staged", recovery_selector=selector)
        assert row.slip_occurred and row.completed and row.extra["retries"] == 1
        assert row.extra["qp_failures"] == 0 and not row.nogo_violated
        assert row.extra.get("recovery_strategies") == ("deeper_bite" if selector else None)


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
    # Only the split and the exposed seeds of the frozen run may name a held-out v5 seed.
    allowed = {("harness", "V5_SPLIT_SEEDS"), ("v5_runner", "EXPOSED_SEEDS")}
    for path in sorted(Path(harness.__file__).parents[1].rglob("*.py")):
        tree = ast.parse(path.read_text())
        declared = {id(n) for a in tree.body if isinstance(a, ast.Assign)
                    and (path.stem, getattr(a.targets[0], "id", None)) in allowed for n in ast.walk(a)}
        for node in ast.walk(tree):
            if (isinstance(node, ast.Constant) and type(node.value) is int
                    and id(node) not in declared):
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
