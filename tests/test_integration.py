"""Closed-loop checks on the real plant, including independent scoring and encoding."""
from dataclasses import asdict, replace
from functools import partial
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from dvrk_tissue_recovery.bench.harness import (
    METHODS, SCENARIOS, UNRECOVERABLE, generate_scenarios, run_case, run_episode,
)
from dvrk_tissue_recovery.bench.integration import (
    DURATION_S, TissueEnvironment, controller_factory, estimator_factory,
)
from dvrk_tissue_recovery.bench.policy import ActionChunkedBC, scripted_demos
from dvrk_tissue_recovery.contracts import FaultSpec
from dvrk_tissue_recovery.sim import DVRKTissueEnv, evaluator
from dvrk_tissue_recovery.sim.evaluator import vessel_clearance
from dvrk_tissue_recovery.bench.sweep import _restore, paired_cases, summarize, summarize_ablations
import mujoco


@pytest.fixture(scope="module")
def policy():
    return ActionChunkedBC().fit(scripted_demos())


def episode(method, scenario, fault, policy, duration=DURATION_S):
    oracle = method == "oracle_dv5_cbf_recovery"
    adapter = TissueEnvironment(fault, duration, oracle=oracle)
    control = controller_factory(method) if method in METHODS[2:] else None
    estimate = estimator_factory("oracle_dv5" if oracle else "fused_sensorless", seed=fault.seed)

    def guarded(obs):
        assert (obs.oracle_tension_N is not None) == oracle
        return estimate(obs)

    try:
        result = run_episode(method, scenario, fault, policy, adapter, guarded, control)
        assert not adapter.env.data.warning.number.any()
        assert result.steps == round(duration * 100)
        assert result.extra["qp_failures"] == 0
        assert not result.extra["timed_out"]
        json.dumps(asdict(result), allow_nan=False)
        return result
    finally:
        adapter.close()


@pytest.mark.slow
def test_five_way_wet_slip(policy, tmp_path):
    assert mujoco.__version__ == "4.2.0"
    fault = dict(generate_scenarios(1))["wet_slip"]
    results = [episode(m, "wet_slip", fault, policy) for m in METHODS]
    bc, rewind, filtered, full, oracle = results
    assert all(r.slip_occurred for r in results)
    # Under RGB tracking and noisy current, require real error reduction
    # against each policy's own effort trace and calibrated interval coverage.
    assert all(1.0 < r.extra["raw_effort_rmse_N"] < 1.6 for r in results)
    for r in results[:-1]:
        assert 0. < r.force_rmse_N < min(.25, .2 * r.extra["raw_effort_rmse_N"])
        assert r.extra["force_coverage"] >= .9
    assert .005 < oracle.force_rmse_N < .015 < full.force_rmse_N
    assert oracle.extra["mean_force_uncertainty_N"] == pytest.approx(.02)
    assert full.extra["mean_force_uncertainty_N"] > .02
    assert not bc.completed and rewind.extra["rewinds"] > 0
    assert policy.rewind_threshold > 0.
    assert all(not r.extra["requires_stop"] for r in results)
    assert not filtered.completed and filtered.extra["interventions"] > 0
    assert not filtered.recovered and filtered.extra["retries"] == 0
    for r in (filtered, full, oracle):
        assert r.extra["qp_solves"] >= r.steps and r.median_qp_ms > 0
        assert not r.nogo_violated and not r.plastic_yield_violated
    for r in (full, oracle):
        assert r.completed and r.recovered and not r.rase_escalated
        assert "slip" in r.extra["regimes"] and r.extra["retries"] == 1
        assert r.extra["interventions"] > 0 and r.force_time_product_Ns > 0
    report = summarize([("wet_slip", fault)], results)
    assert report["qp_failures"] == report["nan_count"] == 0
    assert report["summary"][3]["metrics"]["recovery_pct"]["estimate"] == 100
    assert len(report["paired_tests"]) == 6 * 7
    assert all(r["test"] == "wilcoxon" for r in report["paired_tests"]
               if r["metric"] == "plastic_strain_max")
    checkpoint = tmp_path / "episodes.log"
    checkpoint.write_text("1/5 fast " + json.dumps(asdict(bc)) + "\n")
    jobs = [("fast", "wet_slip", fault, method) for method in METHODS]
    partial = {"fast": []}
    assert _restore(checkpoint, jobs, partial) == 1 and partial["fast"] == [bc]
    with pytest.raises(ValueError, match="Checkpoint mismatch"):
        _restore(checkpoint, jobs[::-1], partial)
    with pytest.raises(ValueError, match="misaligned"):
        summarize([("wet_slip", fault)], results[:-1])


@pytest.mark.slow
def test_paired_traction_channels(policy):
    case, = paired_cases(1, 0)
    modes = ("motor_only", "rgb_only", "fused_sensorless", "oracle_dv5")
    rows = [run_case(METHODS[4] if mode == "oracle_dv5" else METHODS[3], *case, policy,
                     partial(TissueEnvironment, duration_s=.1), estimator_factory, controller_factory,
                     sensorless_mode=mode if mode != "oracle_dv5" else "fused_sensorless")
            for mode in modes]
    report = summarize_ablations([case], rows[2:], rows[:2])
    assert report["seeds"] == [case[1].seed] and len(report["additional_episodes"]) == 2
    assert report["additional_totals"]["qp_solves"] == sum(e.extra["qp_solves"] for e in rows[:2])
    for mode, e in zip(modes, rows, strict=True):
        metrics = report["channels"][mode]
        assert metrics["force_rmse_N"]["estimate"] == e.force_rmse_N
        assert metrics["escalation_fpr_pct"]["n"] == 1
        assert metrics["escalation_tpr_pct"]["estimate"] is None
    with pytest.raises(ValueError, match="misaligned"):
        summarize_ablations([case], rows[2:], [rows[0], rows[0]])


def test_balanced_disjoint_cases():
    cases = list(paired_cases(104, 1000))
    assert [name for name, _ in cases] == list(SCENARIOS) * 13
    assert [s.seed for _, s in cases] == list(range(1000, 1104))
    assert cases[:24] == list(paired_cases(24, 1000))
    hires = list(paired_cases(24, 5000, tissue_mode="hires"))
    fast_seeds, hires_seeds = ([s.seed for _, s in pairs] for pairs in (cases, hires))
    assert set(fast_seeds).isdisjoint(set(hires_seeds))
    assert hires_seeds == list(range(5000, 5024))
    with pytest.raises(ValueError, match="mesh"):
        TissueEnvironment(cases[0][1], tissue_mode="hires")
    with pytest.raises(ValueError, match="mesh"):
        TissueEnvironment(hires[0][1], tissue_mode="fast")


def test_moving_mount_velocity_and_masked_landmarks():
    fault = FaultSpec(trocar_drift=True, visual_occlusion=True,
                      occlusion_start_s=.02, occlusion_duration_s=.02)
    env = DVRKTissueEnv(fault_spec=fault)
    try:
        visible = env.step()
        omega = 2 * np.pi * fault.trocar_drift_freq_hz
        speed = omega * fault.trocar_drift_amp_m * np.cos(omega * visible.timestamp)
        assert visible.ee_vel[1] == pytest.approx(speed, abs=2e-6)
        assert env.data.joint("mount_y").qvel[0] == pytest.approx(speed)
        assert visible.visual_edge.local_strain is not None
        hidden = env.step()
        assert hidden.visual_edge.occluded and hidden.visual_edge.local_strain is None
        np.testing.assert_array_equal(visible.visual_edge.edge_pos_m, hidden.visual_edge.edge_pos_m)
        # The flap estimator must ignore an accidentally populated oracle field.
        assert estimator_factory()(visible) == estimator_factory()(replace(visible, oracle_tension_N=50.))
    finally:
        env.close()


@pytest.mark.parametrize("duration,stop", [(.50, False), (1.0, True)])
@pytest.mark.slow
def test_visual_outage_and_latched_stop(policy, duration, stop):
    fault = FaultSpec(visual_occlusion=True, occlusion_start_s=.65, occlusion_duration_s=duration)
    result = episode(METHODS[3], "visual_occlusion", fault, policy, duration=1.9)
    assert "occluded" in result.extra["regimes"]
    assert result.rase_escalated is stop and result.true_positive_escalation is stop
    assert not result.false_positive_escalation
    if not stop:
        assert result.completed and not result.plastic_yield_violated


@pytest.mark.slow
def test_demo_cli(tmp_path):
    output = tmp_path / "closed-loop.mp4"
    cli = Path(sys.executable).with_name("dvrk-demo")
    # The shared venv may have an editable installation in another worktree.
    source = Path(__file__).resolve().parents[1] / "src"
    log = subprocess.check_output([str(cli), "--output", str(output)], text=True,
                                  env={**os.environ, "PYTHONPATH": str(source)})
    for event in ("Friction drop", "Slip detected", "Regrasp", "QP limiting", "Hold recovered",
                  "Blackout", "Compliant unload", "Jaw release", "Safe stop latched"):
        assert event in log
    counts = re.findall(r"(\d+) frames, (\d+) QP failures", log)
    assert len(counts) == 2 and all(int(failures) == 0 for _, failures in counts)
    with Image.open(tmp_path / "demo_preview.png") as preview:
        assert preview.size == (1440, 810)
        frame = int(re.search(r"Preview frame (\d+)", log).group(1))
        pixels = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(output), "-vf", f"select=eq(n\\,{frame})",
            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        assert preview.convert("RGB").tobytes() == pixels
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=codec_name,avg_frame_rate,nb_read_frames,duration,width,height,pix_fmt",
        "-of", "json", str(output)])
    stream, = json.loads(probe)["streams"]
    assert stream["codec_name"] == "h264" and stream["avg_frame_rate"] == "60/1"
    assert (stream["width"], stream["height"], stream["pix_fmt"]) == (1440, 810, "yuv420p")
    frames = sum(int(n) for n, _ in counts)
    assert float(stream["duration"]) == pytest.approx(frames / 60, abs=.00001)
    assert int(stream["nb_read_frames"]) == frames


@pytest.mark.slow
def test_nominal_tracking_needs_no_retries(policy):
    result = episode(METHODS[3], "nominal", FaultSpec(), policy, duration=1.5)
    assert result.completed and not result.rase_escalated
    assert result.extra["regimes"] == "elastic,no_contact"
    assert result.extra["retries"] == 0 and result.extra["interventions"] > 0
    assert .8 < result.peak_traction_N < 3.5 and not result.nogo_violated
    assert not result.slip_occurred and not result.plastic_yield_violated


def test_strip_fusion_responds_to_motor_jaw_and_visual_channels():
    env = DVRKTissueEnv()
    try:
        rest = env.reset()
        obs = replace(rest, jaw_effort=-.064, jaw_pos=.142, jaw_vel=0.,
                      visual_edge=replace(rest.visual_edge, stretch_m=.004))
        loaded = estimator_factory()(obs)
        assert loaded.contact_detected and .55 < loaded.tension_hat_N < .7
        assert .1 < loaded.tension_uncertainty_N < .3
        effort = obs.joint_effort.copy()
        effort[2] = -2.
        noisy = estimator_factory()(replace(obs, joint_effort=effort))
        assert 0 < noisy.tension_hat_N - loaded.tension_hat_N < .05
        assert not estimator_factory()(replace(obs, jaw_pos=.24)).contact_detected
        visual = replace(obs.visual_edge, stretch_m=.002)
        short = estimator_factory()(replace(obs, visual_edge=visual))
        assert short.tension_hat_N < .5 * loaded.tension_hat_N
        local = replace(obs.visual_edge, local_strain=.61)
        warning = estimator_factory()(replace(obs, visual_edge=local))
        assert warning.regime.value == "yield_onset"
    finally:
        env.close()


@pytest.mark.parametrize("scenario", UNRECOVERABLE)
@pytest.mark.parametrize("method", METHODS[3:])
@pytest.mark.slow
def test_unrecoverable_strata_trigger_latched_rase(policy, scenario, method):
    fault = dict(generate_scenarios(1))[scenario]
    result = episode(method, scenario, fault, policy)
    assert result.extra["requires_stop"] and result.true_positive_escalation
    assert result.rase_escalated and not result.false_positive_escalation
    assert not result.completed and not result.recovered
    onset = {"prolonged_blackout": fault.occlusion_start_s,
             "catastrophic_slip": fault.wet_slip_time_s, "severe_overload_trap": 0.}[scenario]
    timing = result.extra
    assert timing["time_to_escalation_s"] == timing["rase_latch_s"] - onset
    assert timing["time_to_safe_stop_s"] == timing["safe_freeze_s"] - onset
    assert 0 <= timing["time_to_escalation_s"] <= timing["time_to_safe_stop_s"] < DURATION_S
    if scenario == "catastrophic_slip":
        assert result.slip_occurred and result.extra["retries"] == 2
    elif scenario == "prolonged_blackout":
        assert "occluded" in result.extra["regimes"]
    else:
        # The safety controller can arrest loading before the 3.5 N
        # ceiling. Verify a loaded, force-limited stall and latched stop.
        assert result.extra["force_barrier_active"] > 0
        assert result.extra["retries"] == 2
        assert 2. < result.peak_traction_N < evaluator.FORCE_LIMIT_N


@pytest.mark.slow
def test_unfiltered_overload_exceeds_hold_limit(policy):
    fault = dict(generate_scenarios(1))["severe_overload_trap"]
    result = episode(METHODS[0], "severe_overload_trap", fault, policy)
    assert result.peak_traction_N > evaluator.FORCE_LIMIT_N


@pytest.mark.parametrize("mesh,scenario,offset", [
    ("hires", "nominal", 0),
    ("fast", "ood_stiffness_yield", 3),
    ("hires", "ood_stiffness_yield", 3),
])
@pytest.mark.slow
def test_regulated_hold_is_not_a_stall(policy, mesh, scenario, offset):
    fault = dict(generate_scenarios(1, offset, tissue_mode=mesh))[scenario]
    env = partial(TissueEnvironment, tissue_mode=mesh)
    full, oracle = [run_case(method, scenario, fault, policy, env, estimator_factory,
                             controller_factory) for method in METHODS[3:]]
    for result in (full, oracle):
        assert result.completed and not result.rase_escalated and not result.slip_occurred
        assert result.extra["retries"] == result.extra["qp_failures"] == 0
        assert result.extra["nogo_barrier_active"] > 0
        assert result.extra["force_coverage"] >= .9
        if scenario == "ood_stiffness_yield":
            assert result.extra["force_barrier_active"] > 0
    assert .005 < oracle.force_rmse_N < .015 < full.force_rmse_N
    assert oracle.extra["mean_force_uncertainty_N"] < full.extra["mean_force_uncertainty_N"]


def test_material_and_vessel_faults_are_physical_and_reset():
    env = DVRKTissueEnv()
    try:
        faults = dict(generate_scenarios(1))
        model, e = env.model, env.evaluator
        dry = model.flex_stiffness.copy(), model.flex_yield.copy(), model.flex_friction.copy()
        center, clearance = e.nogo_center_m.copy(), e.clearance_m
        vessel = faults["vessel_encroachment"]
        env.reset(vessel)
        np.testing.assert_allclose(e.nogo_center_m, center + [vessel.vessel_shift_m, 0., 0.])
        assert 0. < e.clearance_m < clearance
        for name in ("ood_stiffness_yield", "severe_overload_trap"):
            f = faults[name]
            env.reset(f)
            np.testing.assert_allclose(e.nogo_center_m, center)
            np.testing.assert_allclose(model.flex_stiffness, dry[0] * f.young_scale)
            np.testing.assert_allclose(model.flex_yield, dry[1] * f.yield_scale)
            assert model.flex_friction[0, 0] == dry[2][0, 0] * f.grip_scale
        env.reset(FaultSpec())
        np.testing.assert_array_equal(model.flex_stiffness, dry[0])
        np.testing.assert_array_equal(model.flex_yield, dry[1])
        np.testing.assert_array_equal(model.flex_friction, dry[2])
    finally:
        env.close()


def test_exact_compiled_vessel_side_caps_and_rim():
    env = DVRKTissueEnv()
    try:
        model, data = env.model, env.data
        zone = model.geom("no_go").id
        tip = env.arm.measured_cp(False)[:3, 3]
        r, length = model.geom_size[zone, :2]
        # scene.xml aligns the capsule axis with world Y.
        data.geom_xpos[zone] = tip - [r - .0002, 0., 0.]
        assert vessel_clearance(model, data, zone) == pytest.approx(-.0002)
        data.geom_xpos[zone] = tip - [0., length + r + .001, 0.]
        assert vessel_clearance(model, data, zone) == pytest.approx(.001)
        model.geom_type[zone] = mujoco.mjtGeom.mjGEOM_CYLINDER
        assert vessel_clearance(model, data, zone) == pytest.approx(r + .001)
        data.geom_xpos[zone] = tip - [r + .003, length + .004, 0.]
        assert vessel_clearance(model, data, zone) == pytest.approx(.005)
    finally:
        env.close()


@pytest.mark.slow
def test_hold_is_terminal_and_resets_after_outage_overload_and_release(monkeypatch):
    fault = FaultSpec(visual_occlusion=True, occlusion_start_s=1., occlusion_duration_s=.25)
    adapter = TissueEnvironment(fault, duration_s=2.)
    try:
        adapter.reset()
        e = adapter.env.evaluator
        for i in range(149):
            sample = adapter.step([0., 0., -.01 if 5 <= i < 58 else 0.], .038)
            assert not sample.completed
        assert e.grasped and e.stretch_m > .005 and not e.completed
        adapter.step(np.zeros(3), .038)
        assert e.completed  # 250 ms since the blackout ended
        with monkeypatch.context() as patch:
            patch.setattr(evaluator, "pad_forces", lambda *args: (3.51, [1., 1.], None, None))
            adapter.step(np.zeros(3), .038)
            assert not e.completed
        for _ in range(24):
            adapter.step(np.zeros(3), .038)
        assert not e.completed
        adapter.step(np.zeros(3), .038)
        assert e.completed
        for _ in range(24):
            sample = adapter.step(np.zeros(3), .24)
        assert sample.done and not sample.completed and not e.completed
    finally:
        adapter.close()


@pytest.mark.slow
def test_late_slip_cancels_a_qualifying_hold():
    env = DVRKTissueEnv(fault_spec=FaultSpec(wet_slip=True, wet_slip_time_s=1., wet_slip_mu=.02))
    try:
        e = env.evaluator
        for i in range(99):
            env.step_cartesian_velocity([0., 0., -.01 if 5 <= i < 58 else 0.], .038)
        assert e.completed and not e.slip_occurred
        for _ in range(25):
            env.step_cartesian_velocity(np.zeros(3), .038)
        assert e.slip_occurred and not e.completed and not e.recovered
    finally:
        env.close()


@pytest.mark.parametrize("violation", ["yield", "no_go"])
@pytest.mark.slow
def test_one_physics_step_of_damage_disqualifies_the_final_hold(monkeypatch, violation):
    env = DVRKTissueEnv()
    try:
        e = env.evaluator
        for i in range(100):
            env.step_cartesian_velocity([0., 0., -.01 if 5 <= i < 58 else 0.], .038)
            if i == 84:
                assert e.grasped and e.stretch_m >= .005 and not e.completed
        assert e.completed
        with monkeypatch.context() as patch:
            if violation == "yield":
                patch.setattr(type(e), "plastic_max", property(lambda self: .00101))
            else:
                patch.setattr(e, "_clearance", lambda: -.00001)
            e.update(closing=True, dt=env.physics_dt)
        for _ in range(30):
            env.step_cartesian_velocity(np.zeros(3), .038)
        assert e.grasped and e.stretch_m >= .005 and e.clearance_m > 0. and e.plastic_max == 0.
        assert e.plastic_yield_violated == (violation == "yield")
        assert e.nogo_violated == (violation == "no_go")
        assert not e.completed and not e.recovered
    finally:
        env.close()
