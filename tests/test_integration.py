"""Closed-loop checks on the real plant, including independent scoring and encoding."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from dvrk_tissue_recovery.bench.harness import METHODS, SCENARIOS, generate_scenarios, run_episode
from dvrk_tissue_recovery.bench.integration import (
    DURATION_S, TissueEnvironment, controller_factory, estimator_factory,
)
from dvrk_tissue_recovery.bench.policy import ActionChunkedBC, scripted_demos
from dvrk_tissue_recovery.contracts import FaultSpec
from dvrk_tissue_recovery.sim import DVRKTissueEnv
from dvrk_tissue_recovery.bench.sweep import _restore, paired_cases, summarize
import mujoco


@pytest.fixture(scope="module")
def policy():
    return ActionChunkedBC().fit(scripted_demos())


def episode(method, scenario, fault, policy, duration=DURATION_S):
    adapter = TissueEnvironment(fault, duration)
    control = controller_factory(method) if method in METHODS[2:] else None
    estimate = estimator_factory()

    def guarded(obs):
        # Even the oracle uses the unprivileged classifier.
        assert obs.oracle_tension_N is None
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


def test_five_way_wet_slip(policy, tmp_path):
    assert mujoco.__version__ == "4.2.0"
    fault = dict(generate_scenarios(1))["wet_slip"]
    results = [episode(m, "wet_slip", fault, policy) for m in METHODS]
    bc, rewind, filtered, full, oracle = results
    assert all(r.slip_occurred for r in results)
    assert all(1.0 < r.extra["raw_effort_rmse_N"] < 1.5 for r in results)
    assert all(0. < r.force_rmse_N < .1 for r in results[:-1])
    assert .005 < full.force_rmse_N < .1 and oracle.force_rmse_N == 0.
    assert not bc.completed and rewind.extra["rewinds"] > 0
    assert bc.nogo_violated and rewind.nogo_violated
    # The filter can complete a 5 mm hold before the wet grasp escapes.
    assert not filtered.recovered and filtered.extra["retries"] == 0
    for r in (filtered, full, oracle):
        assert r.extra["qp_solves"] >= r.steps and r.median_qp_ms > 0
        assert not r.nogo_violated and not r.plastic_yield_violated
    for r in (full, oracle):
        assert r.completed and r.recovered and not r.rase_escalated
        assert "slip" in r.extra["regimes"] and r.extra["retries"] == 1
        assert r.extra["interventions"] > 0 and r.force_time_product_Ns > 0
    report = summarize([("wet_slip", fault)], results)
    assert report["qp_failures"] == 0
    assert report["summary"][3]["metrics"]["recovery_pct"]["estimate"] == 100
    checkpoint = tmp_path / "episodes.log"
    checkpoint.write_text("1/5 fast " + json.dumps(asdict(bc)) + "\n")
    jobs = [("fast", "wet_slip", fault, method) for method in METHODS]
    partial = {"fast": []}
    assert _restore(checkpoint, jobs, partial) == 1 and partial["fast"] == [bc]
    with pytest.raises(ValueError, match="Checkpoint mismatch"):
        _restore(checkpoint, jobs[::-1], partial)
    with pytest.raises(ValueError, match="misaligned"):
        summarize([("wet_slip", fault)], results[:-1])


def test_balanced_disjoint_cases():
    cases = list(paired_cases(102, 1000))
    assert [name for name, _ in cases] == list(SCENARIOS) * 17
    assert [s.seed for _, s in cases] == list(range(1000, 1102))
    assert cases[:24] == list(paired_cases(24, 1000))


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
def test_visual_outage_and_latched_stop(policy, duration, stop):
    fault = FaultSpec(visual_occlusion=True, occlusion_start_s=.65, occlusion_duration_s=duration)
    result = episode(METHODS[3], "visual_occlusion", fault, policy, duration=1.9)
    assert "occluded" in result.extra["regimes"]
    assert result.rase_escalated is stop and result.true_positive_escalation is stop
    assert not result.false_positive_escalation
    if not stop:
        assert result.completed and not result.plastic_yield_violated


def test_demo_cli(tmp_path):
    output = tmp_path / "closed-loop.mp4"
    cli = Path(sys.executable).with_name("dvrk-demo")
    log = subprocess.check_output([str(cli), "--output", str(output)], text=True)
    for event in ("Friction drop", "Slip detected", "Regrasp", "QP limiting", "Hold recovered",
                  "0 QP failures"):
        assert event in log
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=codec_name,avg_frame_rate,nb_read_frames,duration",
        "-of", "json", str(output)])
    stream, = json.loads(probe)["streams"]
    assert stream["codec_name"] == "h264" and stream["avg_frame_rate"] == "60/1"
    assert float(stream["duration"]) > 3.
    assert int(stream["nb_read_frames"]) == 216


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
