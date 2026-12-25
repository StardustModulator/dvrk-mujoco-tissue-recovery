"""Fast CPU-only checks for the evaluation boundary, statistics and video."""
import json
from dataclasses import asdict, replace
from time import perf_counter
import subprocess

import numpy as np
import pytest
from scipy.stats import beta

from dvrk_tissue_recovery.bench.demo import Telemetry, render_split_screen_video
from dvrk_tissue_recovery.bench.harness import (
    METHODS, SCENARIOS, Sample, generate_scenarios, run_benchmark, run_episode,
)
from dvrk_tissue_recovery.bench.policy import ActionChunkedBC, scripted_demos
from dvrk_tissue_recovery.bench.stats import (
    COLUMNS, bootstrap_ci, clopper_pearson_ci, format_json, format_markdown,
    paired_wilcoxon_or_mcnemar,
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


def test_scripted_policy():
    start = perf_counter()
    policy = ActionChunkedBC().fit(scripted_demos())
    assert perf_counter() - start < 5
    x, y = next(scripted_demos(1, seed=999))
    predictions = policy.predict_chunk(x)[:, 0]
    np.testing.assert_array_equal(predictions[:, :2], 0.)
    assert np.mean((y - predictions)**2) < 0.01 * y.var()
    # A policy that just copies its inputs can score well offline but never close.
    jaw, stretch, vz = .24, 0., 0.
    for i in range(150):
        _, _, vz, jaw = policy.act([i * .01, jaw, stretch, vz])
        stretch -= vz * .01
    assert .03 < jaw < .06 and .012 < stretch < .014


def test_exact_binomial_limits_and_seeded_bootstrap():
    assert clopper_pearson_ci(0, 10) == pytest.approx((0, 1 - .025**.1))
    assert clopper_pearson_ci(10, 10) == pytest.approx((.025**.1, 1))
    assert clopper_pearson_ci(4, 9) == (beta.ppf(.025, 4, 6), beta.ppf(.975, 5, 5))
    x = np.array([-1., 1., 2., 3., 8.])
    indices = np.random.default_rng(0).integers(len(x), size=(2000, len(x)))
    means = np.sort(x[indices].mean(axis=1))
    # Linear interpolation at ranks .025*1999 and .975*1999.
    expected = (x.mean(), .025*means[49] + .975*means[50], .975*means[1949] + .025*means[1950])
    np.testing.assert_allclose(bootstrap_ci(x), expected, atol=1e-14)
    assert bootstrap_ci([7.]) == (7., 7., 7.)
    for k, n in ((0, 0), (-1, 4), (5, 4)):
        with pytest.raises(ValueError):
            clopper_pearson_ci(k, n)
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


def test_paired_scenarios():
    cases = list(generate_scenarios())
    assert cases == list(generate_scenarios())
    assert len(cases) == 100 * len(SCENARIOS)
    for i in range(100):
        block = dict(cases[i*6:(i+1)*6])
        assert tuple(block) == SCENARIOS
        assert block["nominal"] == FaultSpec(seed=i)
        multi = block["combined"]
        for flag in SCENARIOS[1:-1]:
            assert getattr(block[flag], flag) and getattr(multi, flag)
        assert multi.wet_slip_mu == block["wet_slip"].wet_slip_mu
        assert .005 <= multi.trocar_drift_amp_m <= .015
        assert .2 <= multi.trocar_drift_freq_hz <= .3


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


def controller_factory(method):
    def control(obs, est, action):
        if method == "oracle_dv5_cbf_recovery":
            assert obs.oracle_tension_N == est.tension_hat_N == 2*obs.timestamp
            assert est.tension_uncertainty_N == 0
        else:
            assert obs.oracle_tension_N is None and est.tension_uncertainty_N > 0
        stop = method != "cbf_no_recovery" and obs.timestamp > 0
        return CBFCommand(
            ee_vel_cmd=np.zeros(3), jaw_pos_cmd=.3 if stop else float(action[3]),
            cbf_active=True, slack_used=0., qp_status="rase_stop" if stop else "optimal",
            solve_time_ms=.2, h_force=.1, h_strain=.2, h_nogo=.3,
            safety_tier=SafetyTier.TIER2_RASE_STOP if stop else SafetyTier.NOMINAL,
            recovery_action=RecoveryAction.RASE_STOP_RELEASE if stop else RecoveryAction.TRACK_POLICY,
            retry_count=0, auto_resume_locked=stop)
    return control


def test_five_way_paired_benchmark_and_reports():
    envs = []

    def factory(fault):
        envs.append(MockEnv(fault))
        return envs[-1]

    policy = ActionChunkedBC(epochs=3).fit(scripted_demos(2))
    rows = run_benchmark(factory, lambda: estimate, controller_factory, policy)
    assert len(rows) == 100 * 6 * 5
    assert all(env.closed for env in envs)
    for i in range(0, len(rows), 5):
        group = rows[i:i+5]
        assert tuple(e.method for e in group) == METHODS
        assert len({(e.scenario, e.seed) for e in group}) == 1
        assert all(env.fault is envs[i].fault for env in envs[i:i+5])
        assert envs[i+4].actions[-1][1] == .3
        for e in group:
            assert isinstance(e, EpisodeMetrics) and e.steps == 2
            assert e.peak_traction_N == .4 and e.plastic_yield_violated
            assert e.force_time_product_Ns == pytest.approx(.07)
            assert e.recovered == e.slip_occurred == envs[i].fault.wet_slip
            assert e.nogo_violated == envs[i].fault.trocar_drift
            assert e.rase_escalated == (e.method in METHODS[3:])
            assert e.median_qp_ms == (.2 if e.method in METHODS[2:] else 0.)
            assert e.force_rmse_N == pytest.approx(
                0. if e.method == METHODS[-1] else np.sqrt(.2/3))
    table = format_markdown(rows)
    assert "95% CI" in table and all(label in table for label in COLUMNS.values())
    assert all(method in table for method in METHODS)
    report = json.loads(format_json(rows))
    assert report["confidence"] == .95 and len(report["rows"]) == 30
    base, oracle = (report["rows"][i]["metrics"] for i in (0, 4))
    assert base["recovery_pct"]["estimate"] is None and base["median_qp_ms"]["n"] == 0
    assert oracle["escalation_tpr_pct"]["n"] == oracle["escalation_fpr_pct"]["n"] == 50
    assert oracle["escalation_tpr_pct"]["estimate"] == oracle["escalation_fpr_pct"]["estimate"] == 100
    assert all(m["low"] <= m["estimate"] <= m["high"] for m in oracle.values() if m["n"])
    with pytest.raises(ValueError, match="Duplicate"):
        format_json(rows[:1] * 2)


def test_rewind_commands_a_return_to_checkpoint():
    class Jump:
        def predict_chunk(self, state):
            return np.tile([0.02 if state[0] else 0., 0., 0., .1], (5, 1))

    env = MockEnv(FaultSpec())
    result = run_episode("rewind_il", "nominal", env.fault, Jump(), env, estimate)
    assert result.extra["rewinds"] == 1 and env.actions[-1][0][0] < 0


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
