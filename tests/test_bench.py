"""Fast CPU-only checks for the evaluation boundary, statistics and video."""
import json
from dataclasses import asdict, replace
from time import perf_counter
import subprocess

import numpy as np
import pytest

from dvrk_tissue_recovery.bench.demo import Telemetry, render_split_screen_video
from dvrk_tissue_recovery.bench.harness import (
    METHODS, RECOVERABLE, SCENARIOS, UNRECOVERABLE, RewindIL, Sample, chunk_residual,
    generate_scenarios, mesh_seeds, run_benchmark, run_episode, split_conformal_threshold,
)
from dvrk_tissue_recovery.bench.policy import ActionChunkedBC, policy_state, scripted_demos
from dvrk_tissue_recovery.bench.stats import (
    COLUMNS, bootstrap_ci, wilson_ci, format_json, format_markdown,
    holm_bonferroni, paired_tests, paired_wilcoxon_or_mcnemar,
)
from dvrk_tissue_recovery.contracts import (
    CBFCommand, CRTKObservation, EpisodeMetrics, EstimatorOutput, FaultSpec, RecoveryAction,
    RegimeEstimate, SafetyTier, VisualEdgeObservation,
)


def test_bc_learns_chunks_on_cpu_and_roundtrips(tmp_path):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(320, 3))
    y = np.column_stack((np.sin(x[:, 0]) + x[:, 1], x[:, 2] * 0.25))
    # Explicit future targets let us check every offset, including H-1.
    targets = np.stack([y + 0.1 * j for j in range(5)], axis=1)
    start = perf_counter()
    policy = ActionChunkedBC(seed=8).fit([(x, targets)])
    assert perf_counter() - start < 5
    pred = policy.predict_chunk(x)
    assert pred.shape == (320, 5, 2)
    assert np.mean((pred - targets)**2) < 0.05 * targets.var()
    np.testing.assert_allclose(policy.act(x[0]), pred[0, 0])
    path = tmp_path / "policy.npz"
    policy.save(path)
    np.testing.assert_array_equal(ActionChunkedBC.load(path).predict_chunk(x), pred)
    replica = ActionChunkedBC(seed=8).fit([(x, targets)])
    np.testing.assert_array_equal(replica.predict_chunk(x), pred)


def test_bc_does_not_cross_demo_boundaries():
    x = np.arange(3.)[:, None]
    p = ActionChunkedBC().fit([(x, x), (x + 3, x + 10)])
    np.testing.assert_allclose(p.y_mean, [6, 20/3, 7, 7, 7])
    with pytest.raises(ValueError):
        p.fit([(x, x[:2])])
    with pytest.raises(RuntimeError):
        ActionChunkedBC().act(x[0])


@pytest.mark.slow
def test_closed_loop_demos_and_time_free_policy():
    policy = ActionChunkedBC().fit(scripted_demos())
    x, y = next(scripted_demos(1, seed=999))
    predictions = policy.predict_chunk(x)
    assert predictions.shape == (len(x), policy.horizon, 4)
    assert np.all(np.ptp(predictions[:, 0, :3], axis=0) > 1e-4)
    assert np.mean((y[:, :3] - predictions[:, 0, :3])**2) < .1 * y[:, :3].var()
    assert x[-1, 8] > .005  # measured extension of a real expert hold
    # Returned data cannot poison the in-memory cache.
    x[:] = 0.
    assert next(scripted_demos(1, seed=999))[0][-1, 8] > .005

    obs = MockEnv(FaultSpec()).reset().obs
    shifted = replace(obs, timestamp=1000., oracle_tension_N=12.,
                      visual_edge=replace(obs.visual_edge, timestamp=-999.))
    np.testing.assert_array_equal(policy_state(obs), policy_state(shifted))
    np.testing.assert_array_equal(policy.act(obs), policy.act(shifted))
    moved = replace(obs, ee_pose=obs.ee_pose.copy())
    moved.ee_pose[0, 3] += .001
    assert not np.allclose(policy.act(obs), policy.act(moved))


def test_wilson_score_limits_and_seeded_bootstrap():
    assert wilson_ci(0, 10) == pytest.approx((0, .2775328))
    assert wilson_ci(10, 10) == pytest.approx((.7224672, 1))
    assert wilson_ci(4, 9) == pytest.approx((.18877852, .73334871))
    x = np.array([-1., 1., 2., 3., 8.])
    indices = np.random.default_rng(0).integers(len(x), size=(2000, len(x)))
    means = np.sort(x[indices].mean(axis=1))
    # Linear interpolation at ranks .025*1999 and .975*1999.
    expected = (x.mean(), .025*means[49] + .975*means[50], .975*means[1949] + .025*means[1950])
    np.testing.assert_allclose(bootstrap_ci(x), expected, atol=1e-14)
    assert bootstrap_ci([7.]) == (7., 7., 7.)
    for k, n in ((0, 0), (-1, 4), (5, 4)):
        with pytest.raises(ValueError):
            wilson_ci(k, n)
    with pytest.raises(ValueError):
        bootstrap_ci([])


def test_paired_tests():
    binary = paired_wilcoxon_or_mcnemar([True]*6, [False]*6)
    assert binary["test"] == "mcnemar" and binary["a_only"] == 6
    assert binary["pvalue"] == pytest.approx(2/64)
    signed = paired_wilcoxon_or_mcnemar(np.arange(1, 7), np.zeros(6))
    assert signed["test"] == "wilcoxon" and signed["pvalue"] == pytest.approx(2/64)
    assert paired_wilcoxon_or_mcnemar([2, 3], [2, 3])["pvalue"] == 1
    assert paired_wilcoxon_or_mcnemar([0, 1], [0, 1])["pvalue"] == 1
    with pytest.raises(ValueError):
        paired_wilcoxon_or_mcnemar([0], [0, 1])
    with pytest.raises(ValueError):
        paired_wilcoxon_or_mcnemar([.2], [1], binary=True)
    zero = paired_wilcoxon_or_mcnemar([0, 0], [0, 0], binary=False)
    assert zero["test"] == "wilcoxon" and zero["nonzero_pairs"] == 0 and zero["pvalue"] == 1.


def test_holm_step_down_preserves_order_and_monotonicity():
    # Sorted, uncorrected products are .05, .08, .063, 1.2, .8.
    assert holm_bonferroni([.021, .01, .8, .6, .02]) == pytest.approx([.08, .05, 1, 1, .08])
    assert holm_bonferroni([.25, .25, 0.]) == [.5, .5, 0.]
    for p in ([], [np.nan], [1.1], [-.01]):
        with pytest.raises(ValueError):
            holm_bonferroni(p)


def test_paired_scenarios():
    cases = list(generate_scenarios())
    assert cases == list(generate_scenarios())
    assert len(cases) == 100 * len(SCENARIOS)
    assert RECOVERABLE == ("nominal", "wet_slip", "friable_yield", "transient_occlusion",
                           "vessel_in_margin", "vessel_out_of_margin")
    assert UNRECOVERABLE == ("prolonged_blackout", "catastrophic_slip")
    assert SCENARIOS == RECOVERABLE + UNRECOVERABLE
    shifts = []
    for i in range(100):
        block = dict(cases[i*len(SCENARIOS):(i+1)*len(SCENARIOS)])
        assert tuple(block) == SCENARIOS
        assert {f.seed for f in block.values()} == {1000 + i}
        assert all(not block[name].requires_stop for name in RECOVERABLE)
        assert all(block[name].requires_stop for name in UNRECOVERABLE)
        assert .09 <= block["wet_slip"].wet_slip_mu <= .105
        assert .005 <= block["catastrophic_slip"].wet_slip_mu <= .02
        assert .30 <= block["transient_occlusion"].occlusion_duration_s <= .70
        assert .70 <= block["prolonged_blackout"].occlusion_duration_s <= 1.35
        friable = block["friable_yield"]
        assert friable.stiffness_yield_shift and .85 <= friable.young_scale <= 1.15
        assert 0. < friable.yield_scale < 1.
        inside = block["vessel_in_margin"].vessel_shift_xyz_m
        outside = block["vessel_out_of_margin"].vessel_shift_xyz_m
        assert .0002 <= np.linalg.norm(inside) <= .00045
        assert .0006 <= np.linalg.norm(outside) <= .0014 and outside[0] > 0.
        shifts.append((inside[0], inside[2], outside[2]))
    assert np.all(np.min(shifts, axis=0) < 0.) and np.all(np.max(shifts, axis=0) > 0.)


def test_blackout_distributions_touch_the_timer(monkeypatch):
    # Check support independently of where a finite set of draws lands.
    class Bound:
        def __init__(self, upper):
            self.upper = upper

        def uniform(self, low, high):
            return np.nextafter(high, low) if self.upper else low

    monkeypatch.setattr(np.random, "default_rng", lambda seed: Bound(True))
    transient = dict(generate_scenarios(1))["transient_occlusion"]
    monkeypatch.setattr(np.random, "default_rng", lambda seed: Bound(False))
    prolonged = dict(generate_scenarios(1))["prolonged_blackout"]
    assert np.nextafter(transient.occlusion_duration_s, np.inf) == prolonged.occlusion_duration_s == .70


def test_disjoint_mesh_seeds():
    fast_seeds = mesh_seeds("fast", 3000)
    hires_seeds = mesh_seeds("hires", 3000)
    assert set(fast_seeds).isdisjoint(set(hires_seeds))
    assert fast_seeds == range(1000, 4000) and hires_seeds == range(5000, 8000)
    for mode, seeds in (("fast", fast_seeds), ("hires", hires_seeds)):
        assert {f.seed for _, f in generate_scenarios(10, tissue_mode=mode)} == set(seeds[:10])
        with pytest.raises(ValueError):
            list(generate_scenarios(2, seeds[-1], tissue_mode=mode))
        with pytest.raises(ValueError):
            list(generate_scenarios(1, 5000 if mode == "fast" else 1000, tissue_mode=mode))


class MockEnv:
    def __init__(self, fault):
        self.fault = fault
        self.actions = []
        self.closed = False

    def _sample(self):
        i = len(self.actions)
        t = [0., .1, .3][i]
        pose = np.eye(4)
        pose[0, 3] = i * .001
        edge = VisualEdgeObservation(t, np.zeros(3), np.zeros(3), i * .001)
        # Deliberately plant a bad oracle channel to check isolation.
        obs = CRTKObservation(t, np.zeros(6), np.zeros(6), np.zeros(6), pose,
                              np.zeros(6), .1, 0., 0., edge, oracle_tension_N=999.)
        return Sample(obs, traction_N=.2*i, plastic_strain=.002 if i == 1 else 0.,
                      requires_stop=bool(self.fault.seed % 2) and i == 1,
                      nogo_violated=self.fault.trocar_drift and i == 1,
                      slipped=self.fault.wet_slip and i == 1,
                      recovered=self.fault.wet_slip and i == 2,
                      completed=i == 2 and not self.fault.visual_occlusion, done=i == 2)

    def reset(self):
        return self._sample()

    def step(self, ee_vel_cmd, jaw_pos_cmd):
        self.actions.append((ee_vel_cmd.copy(), jaw_pos_cmd))
        return self._sample()

    def close(self):
        self.closed = True


def estimate(obs):
    assert obs.oracle_tension_N is None
    return EstimatorOutput(obs.timestamp, 0., .1, .01, 0., 0., RegimeEstimate.ELASTIC, True)


SUPERVISED = ("bc_cbf_recovery", "qp_supervisor_direct", "simple_backoff_stop",
              "sensorless_cbf_recovery", "dv5_wrist_ft_cbf")


def controller_factory(method):
    def control(obs, est, action):
        if method == "dv5_wrist_ft_cbf":
            assert obs.oracle_tension_N is None
            assert est.tension_hat_N == 999. and est.tension_uncertainty_N == .02
        else:
            assert obs.oracle_tension_N is None and est.tension_uncertainty_N > 0
        stop = method in SUPERVISED and obs.timestamp > 0
        filtered = method not in ("reactive_admittance", "simple_backoff_stop")
        return CBFCommand(
            ee_vel_cmd=np.zeros(3), jaw_pos_cmd=.3 if stop else float(action[3]),
            cbf_active=filtered, slack_used=0.,
            qp_status="rase_stop" if stop else "optimal" if filtered else "no_qp",
            solve_time_ms=.2 if filtered else 0., h_force=.1, h_strain=.2, h_nogo=.3,
            safety_tier=SafetyTier.TIER2_RASE_STOP if stop else SafetyTier.NOMINAL,
            recovery_action=RecoveryAction.RASE_STOP_RELEASE if stop else RecoveryAction.TRACK_POLICY,
            retry_count=0, auto_resume_locked=stop)
    return control


@pytest.mark.slow
def test_paired_benchmark_and_reports():
    envs = []

    def factory(fault, *, oracle):
        assert oracle == (METHODS[len(envs) % len(METHODS)] == "dv5_wrist_ft_cbf")
        envs.append(MockEnv(fault))
        return envs[-1]

    def estimator(mode, *, seed):
        if mode == "fused_sensorless":
            return estimate
        assert mode == "oracle_dv5"

        def instrument(obs):
            # Deliberately different from scoring truth. Only this estimator
            # may see the channel, and the harness must preserve its interval.
            return EstimatorOutput(obs.timestamp, obs.oracle_tension_N, .02, .01, 0., 0.,
                                   RegimeEstimate.ELASTIC, True)
        return instrument

    policy = ActionChunkedBC().fit(scripted_demos())
    rows = run_benchmark(factory, estimator, controller_factory, policy)
    assert len(rows) == 100 * len(SCENARIOS) * len(METHODS)
    assert all(env.closed for env in envs)
    for i in range(0, len(rows), len(METHODS)):
        group = rows[i:i+len(METHODS)]
        assert tuple(e.method for e in group) == METHODS
        assert len({(e.scenario, e.seed) for e in group}) == 1
        assert all(env.fault is envs[i].fault for env in envs[i:i+len(METHODS)])
        assert envs[i+len(METHODS)-1].actions[-1][1] == .3
        for e in group:
            assert isinstance(e, EpisodeMetrics) and e.steps == 2
            assert e.peak_traction_N == .4 and e.plastic_yield_violated
            assert e.force_time_product_Ns == pytest.approx(.07)
            assert e.slip_occurred == envs[i].fault.wet_slip
            assert not e.completed and not e.recovered  # earlier plastic violation
            assert e.nogo_violated == envs[i].fault.trocar_drift
            assert e.rase_escalated == (e.method in SUPERVISED)
            unfiltered = e.method in ("unconstrained_bc", "reactive_admittance", "simple_backoff_stop")
            assert e.median_qp_ms == (0. if unfiltered else .2)
            assert e.force_rmse_N == pytest.approx(
                np.sqrt(np.mean((999. - np.array([0., .2, .4]))**2))
                if e.method == METHODS[-1] else np.sqrt(.2/3))
    table = format_markdown(rows)
    assert "95% CI" in table and all(label in table for label in COLUMNS.values())
    assert all(method in table for method in METHODS)
    report = json.loads(format_json(rows))
    assert report["confidence"] == .95 and len(report["rows"]) == len(METHODS) * len(SCENARIOS)
    base, oracle = (report["rows"][i]["metrics"] for i in (0, len(METHODS)-1))
    assert base["recovery_pct"]["estimate"] is None and base["median_qp_ms"]["n"] == 0
    assert oracle["escalation_tpr_pct"]["n"] == oracle["escalation_fpr_pct"]["n"] == 50
    assert oracle["escalation_tpr_pct"]["estimate"] == oracle["escalation_fpr_pct"]["estimate"] == 100
    assert oracle["recoverable_completion_pct"]["n"] == 50
    assert base["time_to_safe_stop_s"]["n"] == 0
    assert oracle["time_to_safe_stop_s"]["n"] == 50
    assert oracle["time_to_safe_stop_s"]["estimate"] == pytest.approx(.1)
    assert all(m["lower"] <= m["estimate"] <= m["upper"] for m in oracle.values() if m["n"])
    with pytest.raises(ValueError, match="Duplicate"):
        format_json(rows[:1] * 2)

    # Seed IDs repeat across scenarios here. The pair key must include both.
    pair = [("sensorless_cbf_recovery", "unconstrained_bc")]
    subset = [e for e in rows[:2*len(METHODS)] if e.method in pair[0]]
    tests = paired_tests(reversed(subset), pair)
    assert tests == paired_tests(subset, pair)
    escalation = next(t for t in tests if t["metric"] == "rase_escalated")
    assert escalation["n"] == escalation["a_only"] == 2 and escalation["b_only"] == 0
    assert escalation["pvalue_holm"] == escalation["pvalue"] == .5
    with pytest.raises(ValueError, match="Unmatched"):
        paired_tests(subset[:-1], pair)
    with pytest.raises(ValueError, match="Duplicate"):
        paired_tests(subset + subset[:1], pair)


@pytest.mark.parametrize("bound", [False, True])
@pytest.mark.parametrize("method", ["qp_supervisor_direct", "sensorless_cbf_recovery", "cbf_no_recovery",
                                    "simple_backoff_stop", "reactive_admittance"])
def test_nominal_and_adaptive_rmse_use_each_sample_including_terminal(bound, method):
    class Observer:
        def update(self, obs):
            self.last_nominal_tension_N = obs.timestamp
            return estimate(obs)

        __call__ = update

    class NoNetwork:
        def predict_chunk(self, state):
            raise AssertionError("Network accessed by a scripted method")

    env = MockEnv(FaultSpec())
    observer = Observer()
    result = run_episode(method, "nominal", env.fault, NoNetwork(), env,
                         observer.update if bound else observer, controller_factory(method))
    assert result.force_rmse_N == pytest.approx(np.sqrt(.2 / 3))
    expected = np.sqrt((0. + .1**2 + .1**2) / 3)
    assert result.extra["nominal_force_rmse_N"] == pytest.approx(expected)
    metrics = json.loads(format_json([result]))["rows"][0]["metrics"]
    assert metrics["nominal_force_rmse_N"]["estimate"] == pytest.approx(expected)
    assert metrics["completion_pct"] == pytest.approx(
        dict(k=0, n=1, estimate=0., lower=0., upper=79.34506856))


def test_methods_and_prespecified_comparisons():
    from dvrk_tissue_recovery.bench.sweep import COMPARISONS

    assert METHODS == ("unconstrained_bc", "raw_bc_cbf", "bc_cbf_recovery", "qp_supervisor_direct",
                       "reactive_admittance", "simple_backoff_stop",
                       "cbf_no_recovery", "sensorless_cbf_recovery", "dv5_wrist_ft_cbf")
    full = "sensorless_cbf_recovery"
    assert COMPARISONS == [(full, method) for method in METHODS if method != full]


@pytest.mark.parametrize("damage", [0., .001, .002])
def test_physical_events_are_independent_of_injection_and_use_inclusive_yield(damage):
    class PhysicalSlip(MockEnv):
        def _sample(self):
            sample = super()._sample()
            return replace(sample, slipped=sample.obs.timestamp == .1, recovered=sample.done,
                           plastic_strain=damage if not sample.done else 0.)

    # No injected wet contact. The physical event is briefly visible then
    # the terminal sample reports a regrasp.
    method = "reactive_admittance"
    fault = FaultSpec()
    row = run_episode(method, "nominal", fault, None, PhysicalSlip(fault), estimate,
                      controller_factory(method))
    assert row.extra["actual_slip_occurred"] is True
    assert row.extra["slip_recovered"] is row.recovered is (damage < .001)
    assert row.extra["permanent_stretch"] is row.plastic_yield_violated is (damage >= .001)
    assert row.extra["completed"] is row.completed is (damage < .001)
    assert row.extra["safe_stop_triggered"] is False
    assert row.extra["blackout_duration_s"] == 0.


def test_blackout_duration_clipped_by_truncation():
    method = "reactive_admittance"
    fault = FaultSpec(visual_occlusion=True, occlusion_start_s=.04, occlusion_duration_s=.8)
    result = run_episode(method, "prolonged_blackout", fault, None, MockEnv(fault), estimate,
                         controller_factory(method), max_steps=1)
    assert result.extra["blackout_duration_s"] == pytest.approx(.06)


def test_conditional_recovery_pairs_exclude_unshared_slips():
    a, b = "reactive_admittance", "simple_backoff_stop"
    fault = FaultSpec(wet_slip=True)
    base = run_episode(a, "wet_slip", fault, None, MockEnv(fault), estimate, controller_factory(a))
    rows = []
    for method, events in [(a, [True, False, None]), (b, [False, None, None])]:
        for seed, recovered in enumerate(events):
            rows.append(replace(base, method=method, seed=seed, slip_occurred=recovered is not None,
                                recovered=bool(recovered), completed=recovered is not False))
    rates = [r["metrics"]["actual_slip_recovery"] for r in json.loads(format_json(rows))["rows"]]
    assert [(r["k"], r["n"], r["estimate"]) for r in rates] == [(1, 2, 50.), (0, 1, 0.)]
    paired = next(t for t in paired_tests(rows, [(a, b)]) if t["metric"] == "actual_slip_recovery")
    assert paired["n"] == paired["a_only"] == 1
    no_slips = [row for row in rows if row.seed == 2]
    empty = next(t for t in paired_tests(no_slips, [(a, b)]) if t["metric"] == "actual_slip_recovery")
    assert empty["n"] == 0 and empty["pvalue"] is empty["pvalue_holm"] is None
    for row in json.loads(format_json(no_slips))["rows"]:
        assert row["metrics"]["actual_slip_recovery"]["estimate"] is None


def test_sweep_cli_writes_dev_report_with_frozen_revision(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from dvrk_tissue_recovery.bench import sweep

    class Plant(MockEnv):
        def __init__(self, fault, *, oracle, duration_s, tissue_mode):
            super().__init__(fault)
            self.oracle = oracle

        def _sample(self):
            sample = super()._sample()
            obs = replace(sample.obs, oracle_tension_N=sample.traction_N if self.oracle else None)
            return replace(sample, obs=obs)

    # Keep the real CLI, pairing, estimators, controllers and report writers.
    # Substitute the plant and auxiliary physics runs and execute in process.
    monkeypatch.setattr(sweep, "TissueEnvironment", Plant)
    monkeypatch.setattr(sweep, "ProcessPoolExecutor", lambda **kw: nullcontext(SimpleNamespace(map=map)))
    monkeypatch.setattr(sweep, "scripted_demos", lambda: [(np.zeros((5, 11)), np.zeros((5, 4)))])
    monkeypatch.setattr(sweep, "build", lambda **kw: SimpleNamespace(nflexvert=70))
    counters = dict.fromkeys(sweep.COUNTERS, 0)
    monkeypatch.setattr(sweep, "physics_summary", lambda: counters)
    monkeypatch.setattr(sweep, "measure_release", lambda policy: dict(
        immediate=counters, two_phase=counters, recoil_reduction_pct=0.))
    output = tmp_path / "nested" / "dev.json"
    sweep.main(["--fast", "1", "--hires", "1", "--seed", "1004", "--output", str(output)])
    report = json.loads(output.read_text())
    assert report["split"] == "dev"
    assert (report["first_seed"], report["first_hires_seed"]) == (1004, 5004)
    assert report["frozen_commit_sha"] == subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip()
    assert isinstance(report["git_dirty"], bool)
    assert "Wilson" in report["intervals"] and "Nominal RMSE" in sweep.summary_markdown(report)
    for mesh in ("fast", "hires"):
        assert len(report[mesh]["summary"]) == len(METHODS)
        for row in report[mesh]["summary"]:
            assert row["metrics"]["nominal_force_rmse_N"]["n"] == 1
        tests = [t for t in report[mesh]["paired_tests"] if t["metric"] == "completed"]
        assert len(tests) == len(METHODS) - 1
        assert all(t["test"] == "mcnemar" and "pvalue_holm" in t for t in tests)


@pytest.mark.slow
def test_harness_does_not_clock_or_truncate_bc_actions():
    class Shifted(MockEnv):
        def _sample(self):
            sample = super()._sample()
            obs = sample.obs
            edge = replace(obs.visual_edge, timestamp=obs.timestamp + 10.)
            return replace(sample, obs=replace(obs, timestamp=edge.timestamp, visual_edge=edge))

    policy = ActionChunkedBC().fit(scripted_demos())
    baseline, shifted = MockEnv(FaultSpec()), Shifted(FaultSpec())
    for env in (baseline, shifted):
        run_episode("unconstrained_bc", "nominal", env.fault, policy, env, estimate)
    for (velocity, jaw), (other, opening) in zip(baseline.actions, shifted.actions, strict=True):
        assert np.any(velocity)
        np.testing.assert_array_equal(velocity, other)
        assert jaw == opening


@pytest.mark.slow
def test_early_recovery_is_not_carried_through_failure_or_truncation():
    class LateLoss(MockEnv):
        def _sample(self):
            sample = super()._sample()
            return replace(sample, slipped=True, recovered=not sample.done, completed=True,
                           plastic_strain=0., requires_stop=False)

    policy = ActionChunkedBC(epochs=1).fit(scripted_demos(1))
    for limit in (1, 2):
        env = LateLoss(FaultSpec())
        r = run_episode("unconstrained_bc", "nominal", env.fault, policy, env, estimate,
                        max_steps=limit)
        assert r.extra["timed_out"] == (limit == 1)
        assert r.slip_occurred and not r.completed and not r.recovered


def test_conformal_rewind_restores_latest_verified_grasp():
    # ceil((9 + 1) * .8) = 8, with no interpolation.
    threshold = split_conformal_threshold(np.arange(1, 10) * 1e-5, alpha=.2)
    assert threshold == pytest.approx(8e-5)
    with pytest.raises(ValueError):
        split_conformal_threshold([1., 2.], alpha=.01)
    chunk = np.tile([0., 0., -.02, .038], (5, 1))
    jump = chunk.copy()
    jump[:, 2] *= -1.
    assert chunk_residual(chunk, chunk) == 0. < threshold < chunk_residual(chunk, jump)

    def observed(stretch, *, occluded=False):
        obs = MockEnv(FaultSpec()).reset().obs
        obs.ee_pose[2, 3] = .1204 - stretch
        return replace(obs, jaw_pos=.142, jaw_effort=-.06, visual_edge=replace(
            obs.visual_edge, occluded=occluded, stretch_m=stretch))

    monitor = RewindIL(threshold)
    for stretch in [0., .0021, .0051]:
        np.testing.assert_array_equal(monitor.act(observed(stretch), chunk), chunk[0])
    monitor.act(observed(.008, occluded=True), chunk)
    assert len(monitor.checkpoints) == 4
    command = monitor.act(observed(.0085), jump)
    assert command[2] > 0 and command[3] == .038
    assert monitor.returning and monitor.previous is None and monitor.attempts == 1
    # The intermediate pose, far from the start, terminates the return.
    monitor.act(observed(.0051), chunk)
    assert not monitor.returning
    np.testing.assert_array_equal(monitor.act(observed(.0051), chunk), chunk[0])


@pytest.mark.slow
def test_latched_stop_keeps_releasing_and_scores_physics_substeps():
    class ReleaseEnv(MockEnv):
        def _sample(self):
            return replace(super()._sample(), peak_traction_N=.6, force_time_product_Ns=.09)

    method = "sensorless_cbf_recovery"
    control = controller_factory(method)

    def release(obs, estimate, action):
        return replace(control(obs, estimate, action), jaw_pos_cmd=.1 + obs.timestamp,
                       recovery_action=RecoveryAction.RASE_STOP_RELEASE,
                       safety_tier=SafetyTier.TIER2_RASE_STOP, auto_resume_locked=True)

    # Seed 1's stop condition first appears *after* the controller escalates.
    env = ReleaseEnv(FaultSpec(seed=1))
    policy = ActionChunkedBC(epochs=1).fit(scripted_demos(1))
    result = run_episode(method, "nominal", env.fault, policy, env, estimate, release)
    assert result.false_positive_escalation
    assert [jaw for _, jaw in env.actions] == [.1, .2]
    assert result.peak_traction_N == .6 and result.force_time_product_Ns == .09


@pytest.mark.slow
def test_render_split_screen_60_fps(tmp_path):
    data = [Telemetry(i/60, np.full((4, 20), .001*i), .02*i, .002, .01*i, .1-i*.05,
                      .04-i*.02, .01*i/60, RegimeEstimate.SLIP, tier,
                      np.array([[20, 10], [80, 10], [80, 80], [20, 80]]))
            for i, tier in enumerate(list(SafetyTier) * 2)]
    frames = np.full((len(data), 96, 96, 3), 48, np.uint8)
    path = tmp_path / "bench.mp4"
    assert render_split_screen_video(iter(frames), map(asdict, data), path) == path
    result = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=avg_frame_rate,nb_read_frames,width,height,codec_name",
        "-of", "json", str(path)])
    stream, = json.loads(result)["streams"]
    assert stream == {"avg_frame_rate": "60/1", "nb_read_frames": str(len(data)),
                      "width": 1280, "height": 720, "codec_name": "h264"}
    original = path.read_bytes()
    with pytest.raises(ValueError):
        render_split_screen_video(frames[:1], data, path)
    assert path.read_bytes() == original


def test_oracle_cannot_fall_back_to_evaluator_force():
    class Uninstrumented(MockEnv):
        def reset(self):
            sample = super().reset()
            return replace(sample, obs=replace(sample.obs, oracle_tension_N=None))

    method = "dv5_wrist_ft_cbf"
    env = Uninstrumented(FaultSpec())
    with pytest.raises(ValueError, match="instrumented observation"):
        run_episode(method, "nominal", env.fault, ActionChunkedBC(), env, estimate,
                    controller_factory(method))
