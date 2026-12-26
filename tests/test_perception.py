"""Synthetic CRTK traces and the perception/control simulator firewall."""

import ast
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dvrk_tissue_recovery.contracts import (
    CRTKObservation,
    EstimatorOutput,
    RegimeEstimate,
    VisualEdgeObservation,
)
from dvrk_tissue_recovery.perception import (
    GeneralizedMomentumObserver,
    SensorlessMultimodalEstimator,
)
from dvrk_tissue_recovery.perception.oracle import SensorizedJawOracleEstimator
from dvrk_tissue_recovery.perception.strip import StripEstimator


def _imports(tree):
    """Include imports inside functions, type guards and literal dynamic imports."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.module:
                yield node.lineno, node.module
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
            if name in ("__import__", "import_module") and isinstance(node.args[0], ast.Constant):
                yield node.lineno, str(node.args[0].value)


def test_simulator_firewall():
    src = Path(__file__).resolve().parents[1] / "src"
    modules = []
    for name in ("perception", "control"):
        folder = src / "dvrk_tissue_recovery" / name
        files = sorted(folder.rglob("*.py"))
        assert files, f"No sources found in {folder}"
        for path in files:
            source = path.read_text(encoding="utf-8")
            assert not re.search(r"mj(?:Data|Model)", source, re.IGNORECASE), path
            if name == "perception" and path.name != "oracle.py":
                assert "oracle_tension_N" not in source, path
            for lineno, imported in _imports(ast.parse(source, filename=str(path))):
                assert "mujoco" not in imported.split("."), (path, lineno)
            module = path.relative_to(src).with_suffix("")
            if module.name == "__init__":
                module = module.parent
            modules.append(".".join(module.parts))

    # Catch transitive imports in a fresh interpreter even if other tests
    # have already loaded a simulator into the main pytest process.
    check_imports = """
import importlib
import sys
sys.path.insert(0, sys.argv[1])
import dvrk_tissue_recovery.perception
assert "dvrk_tissue_recovery.perception.oracle" not in sys.modules
for name in sys.argv[2:]:
    importlib.import_module(name)
assert "mujoco" not in sys.modules
"""
    subprocess.run([sys.executable, "-B", "-c", check_imports, str(src), *modules], check=True)


def sample(
    t=0.0,
    stretch=0.0,
    load=0.0,
    *,
    speed=0.0,
    jaw=0.052,
    jaw_effort=-0.00025,
    edge_speed=None,
    tip_travel=None,
):
    """Hanging strip, downward pull, independently adjustable optical flow."""
    insertion = 0.12 - (stretch if tip_travel is None else tip_travel)
    pose = np.eye(4)
    pose[2, 3] = insertion
    return CRTKObservation(
        timestamp=t,
        joint_pos=np.array([0.0, 0, insertion, 0, 0, 0]),
        joint_vel=np.array([0.0, 0, -speed, 0, 0, 0]),
        joint_effort=np.array([0.0, 0, -load + 0.055 - 1.8 * speed, 0, 0, 0]),
        ee_pose=pose,
        ee_vel=np.array([0.0, 0, -speed, 0, 0, 0]),
        jaw_pos=jaw,
        jaw_vel=0.0,
        jaw_effort=jaw_effort,
        visual_edge=VisualEdgeObservation(
            timestamp=t,
            edge_pos_m=np.array([0.0, 0, 0.126 - stretch]),
            edge_vel_mps=np.array([0.0, 0, -(speed if edge_speed is None else edge_speed)]),
            stretch_m=stretch,
        ),
    )


def _drive_model(dt=.005):
    # Leave two undriven coordinates and nonzero, distinct MJCF baselines.
    return SimpleNamespace(
        opt=SimpleNamespace(timestep=dt),
        jnt_dofadr=np.arange(1, 10),
        actuator_trnid=np.column_stack((np.arange(1, 9), np.full(8, -1))),
        dof_frictionloss=np.linspace(.001, .01, 10),
        dof_damping=np.linspace(.01, .1, 10),
    )


def test_transmission_randomizes_from_base_and_replays_without_compounding():
    from dvrk_tissue_recovery.sim.disturbance import TransmissionDisturbance

    model = _drive_model()
    friction, damping = model.dof_frictionloss.copy(), model.dof_damping.copy()
    plant = TransmissionDisturbance(model, seed=1000)

    def episode():
        stationary = np.zeros(8)
        initial = plant.load(stationary)[2]
        for _ in range(round(2.6 / plant.dt)):
            final = plant.load(stationary)[2]
        assert .25 <= abs(initial) <= .45
        assert .20 <= abs(final - initial) <= .40
        np.testing.assert_array_equal(model.dof_frictionloss[:2], friction[:2])
        np.testing.assert_array_equal(model.dof_damping[:2], damping[:2])
        coulomb = (model.dof_frictionloss - friction)[2:] / plant._coulomb
        viscous = (model.dof_damping - damping)[2:] / plant._viscous
        assert np.all((.60 <= coulomb) & (coulomb <= 1.50))
        assert np.all((.65 <= viscous) & (viscous <= 1.45))
        return (coulomb, viscous, plant.load(np.full(8, .02)), plant.sample(stationary))

    first = episode()
    plant.reset(1001)
    second = episode()
    assert all(not np.array_equal(a, b) for a, b in zip(first, second))
    for _ in range(2):
        plant.reset(1000)
        np.testing.assert_array_equal(episode(), first)


def test_free_space_bias_tracking_and_independent_nominal_replay():
    from dvrk_tissue_recovery.sim.disturbance import TransmissionDisturbance

    model = _drive_model()
    plant = TransmissionDisturbance(model, seed=1000)
    adaptive = GeneralizedMomentumObserver()
    nominal = GeneralizedMomentumObserver(adaptive=False)
    errors = []
    seeds = range(1000, 1008)
    for seed in seeds:
        plant.reset(seed)
        adaptive.reset()
        nominal.reset()
        assert adaptive.last_nominal_tension_N == 0.
        # Alternate stationary and constant-speed free approaches. The
        # synthetic motor balances both joint losses and the cable/seal load.
        velocity = np.zeros(8)
        velocity[2] = -.006 if seed % 2 else 0.
        friction = np.sign(velocity) * model.dof_frictionloss[2:]
        damping = velocity * model.dof_damping[2:]
        for i in range(round(2.6 / plant.dt)):
            t = i * plant.dt
            obs = sample(t, jaw=.24, jaw_effort=0., speed=-velocity[2],
                         tip_travel=-t * velocity[2])
            motor = plant.sample(plant.load(velocity) + friction + damping)
            obs.joint_effort[2] = .055 + motor[2]
            estimate = adaptive.update(obs)
            baseline = nominal.update(obs)
            assert adaptive.last_nominal_tension_N == baseline.tension_hat_N
            assert np.isfinite([*estimate, *baseline]).all()
            assert estimate.tension_uncertainty_N > adaptive.bias_bound_N
            if obs.timestamp >= .6:
                errors.append((adaptive.signed_tension_N, nominal.signed_tension_N,
                               estimate.tension_hat_N, baseline.tension_hat_N))
    signed, raw, rectified, nominal_rectified = np.asarray(errors).T
    # Compare per-episode signed means so opposite offsets cannot cancel.
    corrected_bias = signed.reshape(len(seeds), -1).mean(axis=1)
    nominal_bias = raw.reshape(len(seeds), -1).mean(axis=1)
    assert _rms(corrected_bias) < .5 * _rms(nominal_bias)
    assert _rms(signed) < _rms(raw)
    assert _rms(rectified) < _rms(nominal_rectified)

    # A grasped, sustained load must not be learned as a free-space offset.
    adaptive.reset()
    for i in range(100):
        result = adaptive.update(sample(.01 * i, load=2.))
        assert result.tension_hat_N == adaptive.last_nominal_tension_N


@pytest.mark.parametrize("mode", ["motor_only", "fused_sensorless", "rgb_only", "oracle_dv5"])
def test_strip_exposes_nominal_motor_baseline_only_in_motor_modes(mode):
    estimator = StripEstimator(mode=mode)
    obs = replace(sample(load=1.5), oracle_tension_N=1.5)
    estimator(obs)
    expected = GeneralizedMomentumObserver(adaptive=False).update(obs).tension_hat_N
    uses_motor = mode in ("motor_only", "fused_sensorless")
    assert estimator.last_nominal_tension_N == (expected if uses_motor else 0.)
    estimator.reset()
    assert estimator.last_nominal_tension_N == 0.


@pytest.mark.parametrize("dt", [0.0005, 0.005, 0.02])
def test_noisy_mismatched_arm_tracks_traction_with_calibrated_bounds(dt):
    observer = GeneralizedMomentumObserver()
    rng = np.random.default_rng(51)
    t = np.arange(0, 4, dt)
    freq = np.pi
    extension = 0.007 * (1 - np.cos(freq * t))
    tension = 1.25 + 350 * extension
    hysteresis = 0.0
    trace = []
    for time, x, force in zip(t, extension, tension):
        speed = 0.007 * freq * np.sin(freq * time)
        acceleration = 0.007 * freq**2 * np.cos(freq * time)
        obs = sample(time, x, force, speed=speed)
        # Separate synthetic plant with biased gravity compensation, larger
        # moving mass, direction memory, dry friction and effort noise.
        hysteresis += (1 - np.exp(-dt / 0.045)) * (np.tanh(speed / 0.001) - hysteresis)
        friction = 0.85 * hysteresis + 0.35 * np.sign(speed)
        obs.joint_effort[2] = (
            -force - 0.27 * acceleration + 0.085 - 2.6 * speed - friction + rng.normal(0, 0.22)
        )
        obs.joint_vel[2] += rng.normal(0, 0.0004)
        obs.joint_pos[2] += rng.normal(0, 0.00002)
        trace.append(observer.update(obs))

    estimate, width = np.asarray(trace).T
    error = estimate - tension
    assert np.all(np.isfinite(trace)) and np.min(trace) >= 0
    assert np.sqrt(np.mean(error**2)) < 1.3
    assert np.corrcoef(estimate, tension)[0, 1] > 0.8
    assert np.mean(np.abs(error) <= width) >= 0.97
    assert np.mean(width) < 2.0 and np.max(width) < 3.5


def test_momentum_increment_cancels_acceleration_with_irregular_sampling():
    observer = GeneralizedMomentumObserver(mass_kg=0.25, gravity_compensation=1.0)
    t = 0.0
    speed = 0.0
    for dt in [0.0, 0.003, 0.001, 0.007, 0.012, 0.004]:
        t += dt
        acceleration = 3.0 if dt else 0.0
        speed += acceleration * dt
        obs = sample(t, speed=speed)
        obs.joint_effort[2] = -2.0 - 2.0 * speed - 0.25 * acceleration
        assert observer.update(obs).tension_hat_N == pytest.approx(2.0)


def test_uncertainty_adapts_to_reversal_pivot_drift_and_residual_variance():
    observer = GeneralizedMomentumObserver()
    base = observer.update(sample(speed=0.01)).tension_uncertainty_N
    observer.update(sample(0.01))
    reversal = observer.update(sample(0.02, speed=-0.01))
    assert reversal.tension_uncertainty_N > base + 0.5
    for i in range(3, 101):
        steady = observer.update(sample(i * 0.01, speed=-0.01))
    assert steady.tension_uncertainty_N == pytest.approx(base, abs=0.01)
    drift = sample(1.01, speed=-0.01)
    drift.ee_pose[0, 3] += 0.01
    assert observer.update(drift).tension_uncertainty_N > base + 0.5
    observer.reset()
    for i in range(100):
        noisy = observer.update(sample(i * 0.01, load=2 + (-1)**i * 1.2))
    assert noisy.tension_uncertainty_N > base + 0.5


def pull(estimator, *, plateau=None):
    results = []
    for i in range(81):
        x = i * 0.0002
        force = 280 * (x if plateau is None else min(x, plateau))
        results.append(estimator.update(sample(0.01 * i, x, force, speed=0.02)))
    return results


def test_tracking_edge_softening_is_yield_and_linear_loading_or_a_hold_is_not():
    estimator = SensorlessMultimodalEstimator()
    elastic = pull(estimator)
    assert all(e.regime is RegimeEstimate.ELASTIC and e.contact_detected for e in elastic)
    assert elastic[-1].strain_hat == pytest.approx(0.016 / 0.036)
    for i in range(81, 120):
        hold = estimator.update(sample(0.01 * i, 0.016, 4.48))
        assert hold.regime is RegimeEstimate.ELASTIC

    estimator.reset()
    softening = pull(estimator, plateau=0.010)
    assert softening[:51] == elastic[:51]
    assert all(e.regime is RegimeEstimate.YIELD_ONSET for e in softening[-10:])
    assert softening[-1].yield_score > 0.9
    assert softening[-1].slip_score < 0.1
    estimator.reset()
    assert pull(estimator) == elastic


@pytest.mark.parametrize("camera_divisor", [1, 3])
@pytest.mark.parametrize("knee_N", [1.3, 1.5, 1.8])
def test_early_softening_against_identical_elastic_prefix(camera_divisor, knee_N):
    rng = np.random.default_rng(1000)
    elastic, friable = StripEstimator(), StripEstimator()
    detected = False
    for i in range(85):
        t, stretch = i * .01, i * .0001
        load = 290. * stretch
        obs = sample(t, stretch, load + rng.normal(0., .035), speed=.01)
        if camera_divisor > 1:
            capture = .01 * (i - i % camera_divisor)
            obs = replace(obs, visual_edge=replace(obs.visual_edge, capture_timestamp_s=capture))
        nominal = elastic(obs)
        assert nominal.regime is RegimeEstimate.ELASTIC
        effort = obs.joint_effort.copy()
        # The tangent falls to 10% while the jaws and edge keep moving together.
        effort[2] += .90 * max(0., load - knee_N)
        soft = friable(replace(obs, joint_effort=effort))
        if load <= knee_N:
            assert soft == nominal
        if soft.regime is RegimeEstimate.YIELD_ONSET:
            assert soft.slip_score < .5
            detected = True
    assert detected


def test_local_elongation_needs_independent_images_and_slip_takes_priority():
    estimator = StripEstimator()
    for i in range(61):
        t, x = .01 * i, .0002 * i
        obs = sample(t, x, 155. * x - 35. * max(0., x - .0084), speed=.02)
        # Only fresh frames resolve the local contour. Between frames even
        # a large predicted distortion must not initiate a warning.
        local = (.25 * x + 2. * max(0., x - .0084)) / .036 if i % 3 == 0 else .65
        edge = replace(obs.visual_edge, capture_timestamp_s=.01 * (i - i % 3),
                       local_strain=local)
        result = estimator(replace(obs, visual_edge=edge))
        if i < 42:
            assert result.regime is RegimeEstimate.ELASTIC
    assert result.regime is RegimeEstimate.YIELD_ONSET
    escaped = sample(.63, .009, .3, tip_travel=.0126)
    edge = replace(escaped.visual_edge, capture_timestamp_s=.63, local_strain=local)
    assert estimator(replace(escaped, visual_edge=edge)).regime is RegimeEstimate.SLIP


def test_noisy_breakaway_does_not_mimic_tissue_softening():
    # Same noisy observation stream for matched elastic and yielding pulls.
    # A 1.2 N rise in motor bias occurs as the stationary arm starts moving.
    for seed in range(20):
        rng = np.random.default_rng(seed)
        elastic = SensorlessMultimodalEstimator()
        yielding = SensorlessMultimodalEstimator()
        for i in range(-10, 81):
            t = 0.01 * i
            x = max(0, i) * 0.0002
            speed = 0.02 if i > 0 else 0.0
            bias = 1.2 * (1 - np.exp(-max(t, 0) / 0.035)) + rng.normal(0, 0.22)
            obs = sample(t, x, 280 * x + bias, speed=speed, edge_speed=speed + rng.normal(0, 0.001))
            edge = replace(obs.visual_edge, stretch_m=x + rng.normal(0, 0.00003))
            obs = replace(obs, visual_edge=edge)
            assert elastic(obs).regime is RegimeEstimate.ELASTIC
            effort = obs.joint_effort.copy()
            effort[2] += 280 * max(x - 0.010, 0)
            softened = yielding(replace(obs, joint_effort=effort))
            assert softened.regime is not RegimeEstimate.SLIP
        assert softened.regime is RegimeEstimate.YIELD_ONSET


def test_coherent_unloading_is_not_a_slip_or_yield():
    estimator = SensorlessMultimodalEstimator()
    pull(estimator)
    for i in range(1, 81):
        x = 0.016 - 0.0002 * i
        result = estimator(sample(0.8 + 0.01 * i, x, 280 * x, speed=-0.02))
        assert result.regime is RegimeEstimate.ELASTIC


@pytest.mark.parametrize("cue", ["flow", "travel", "drop", "drop_and_flow", "snap", "jaw_velocity"])
def test_slip_cues_are_independent_and_override_softening(cue):
    estimator = SensorlessMultimodalEstimator()
    pull(estimator, plateau=0.010)
    if cue == "jaw_velocity":
        estimator.update(sample(0.805, 0.0161, 2.8, speed=0.02, jaw=0.034))
    for i in range(1, 5):
        x = 0.016 + i * 0.0002
        obs = sample(
            0.8 + i * 0.01,
            x,
            0.1 if "drop" in cue else 2.8,
            speed=0.02,
            edge_speed=-0.01 if "flow" in cue else 0.02,
            tip_travel=x + 0.0015 if cue == "travel" else x,
            jaw=0.005 if cue == "snap" else 0.052,
        )
        if cue == "jaw_velocity":
            obs = replace(obs, jaw_pos=0.029, jaw_vel=-1.0)
        result = estimator.update(obs)
        if result.regime is RegimeEstimate.SLIP:
            break
    assert result.regime is RegimeEstimate.SLIP
    assert 0.5 <= result.slip_score <= 1 and result.yield_score == 0


@pytest.mark.parametrize("occluded,confidence", [(True, 1.0), (False, 0.1)])
def test_unavailable_vision_uses_kinematics_and_widens_bounds(occluded, confidence):
    estimator = SensorlessMultimodalEstimator()
    visible = estimator.update(sample(0, 0.006, 2, speed=0.02))
    obs = sample(0.05, 0.007, 2, speed=0.02)
    edge = replace(
        obs.visual_edge, occluded=occluded, confidence=confidence, stretch_m=np.nan,
        edge_pos_m=np.full(3, np.nan), edge_vel_mps=np.full(3, np.nan),
    )
    hidden = estimator.update(replace(obs, visual_edge=edge))
    assert hidden.regime is RegimeEstimate.OCCLUDED and hidden.contact_detected
    assert hidden.strain_hat == pytest.approx(0.007 / 0.036)
    assert hidden.tension_hat_N == pytest.approx(visible.tension_hat_N)
    assert hidden.tension_uncertainty_N > visible.tension_uncertainty_N
    assert hidden.slip_score == hidden.yield_score == 0
    restored = estimator.update(sample(0.10, 0.008, 2, speed=0.02))
    assert restored.regime is RegimeEstimate.ELASTIC
    assert restored.tension_uncertainty_N == pytest.approx(visible.tension_uncertainty_N)


def test_open_jaws_or_unloaded_empty_pinch_clear_contact_history():
    estimator = SensorlessMultimodalEstimator()
    pull(estimator, plateau=0.010)
    released = estimator.update(sample(0.9, 0.01, 2, jaw=0.24))
    empty = estimator.update(sample(1.0, jaw=0.01, jaw_effort=0))
    for result in (released, empty):
        assert result.regime is RegimeEstimate.NO_CONTACT and not result.contact_detected
        assert result.slip_score == result.yield_score == result.strain_hat == 0
    assert estimator.update(sample(1.1)).regime is RegimeEstimate.ELASTIC


def test_blind_snap_preserves_kinematic_slip_warning_on_contact_loss():
    estimator = SensorlessMultimodalEstimator()
    estimator(sample())
    empty = sample(0.01, jaw=0.005, jaw_effort=0.0)
    hidden = estimator(replace(empty, visual_edge=replace(empty.visual_edge, occluded=True)))
    assert hidden.regime is RegimeEstimate.OCCLUDED
    assert hidden.slip_score == 1.0 and not hidden.contact_detected
    assert estimator(sample(0.02, jaw=0.005, jaw_effort=0.0)).regime is RegimeEstimate.NO_CONTACT


def test_oracle_requires_explicit_signal_and_sensorless_is_invariant_to_it():
    oracle = SensorizedJawOracleEstimator()
    plain = SensorlessMultimodalEstimator()
    with_extra_signal = SensorlessMultimodalEstimator()
    with pytest.raises(ValueError, match="oracle_tension_N"):
        oracle.update(sample())
    for i in range(20):
        obs = sample(0.01 * i, 0.0002 * i, 0.05 * i, speed=0.02)
        measured = replace(obs, oracle_tension_N=3.0 + i)
        result = oracle(measured)
        assert isinstance(result, EstimatorOutput)
        assert result.tension_hat_N == measured.oracle_tension_N
        assert 0 <= result.tension_uncertainty_N < 0.05
        assert plain(obs) == with_extra_signal(measured)
    oracle.reset()
    assert oracle(replace(sample(), oracle_tension_N=0.0)).tension_hat_N == 0


def _rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


@pytest.mark.parametrize("young_scale,stroke", [(1., .0132), (3., .0065), (5., .0045)])
@pytest.mark.slow
def test_rendered_pull_stiffness_and_blackout(young_scale, stroke):
    """Score on the evaluator side only, with no material inputs to perception."""
    from dvrk_tissue_recovery.contracts import FaultSpec
    from dvrk_tissue_recovery.sim import DVRKTissueEnv
    from dvrk_tissue_recovery.sim.scene import CLOSE, OPEN

    modes = ("motor_only", "rgb_only", "fused_sensorless", "oracle_dv5")
    estimators = [SensorlessMultimodalEstimator(mode=mode, seed=1) for mode in modes]
    fault = FaultSpec(seed=1, stiffness_yield_shift=True, young_scale=young_scale,
                      visual_occlusion=True, occlusion_start_s=1.30, occlusion_duration_s=.45)
    env = DVRKTissueEnv(fault_spec=fault, oracle=True)
    displacement, traction, motor_error, fused_error, weights = [], [], [], [], []
    blind_motor_error, blind_oracle_error, covered = [], [], []
    radii = []
    exposures = set()
    try:
        obs = env.reset()
        for i in range(181):
            if i:
                k = i - 1
                jaw = CLOSE + (OPEN - CLOSE) * max(0., 1 - k / 15)
                vz = -stroke * np.pi * np.sin(np.pi * (k - 24.5) / 50) if 25 <= k < 75 else 0.
                obs = env.step_cartesian_velocity([0., 0., vz], jaw)
            motor, rgb, fused, oracle = [estimator(obs) for estimator in estimators]
            radii.append(obs.joint_pos[2])
            truth = env.evaluator.traction_N
            edge = obs.visual_edge
            assert edge.occluded == (130 <= i < 175)
            assert motor.motor_weight == 1. and motor.rgb_weight == 0.
            assert fused.motor_weight + fused.rgb_weight == pytest.approx(1.)
            assert 0 < fused.stiffness_variance and 0 < fused.K_hat_N_per_m
            if i < 130:
                exposures.add(edge.capture_timestamp_s)
                displacement.append(edge.stretch_m - env.evaluator.stretch_m)
                assert rgb.motor_weight == 0. and rgb.rgb_weight == 1.
                assert rgb.K_hat_N_per_m == 155.
                if 1.5 <= truth <= 3.:
                    traction.append(truth)
                    motor_error.append(motor.tension_hat_N - truth)
                    fused_error.append(fused.tension_hat_N - truth)
                    weights.append(fused.motor_weight)
                    covered.append(abs(fused_error[-1]) <= fused.tension_uncertainty_N)
            if i == 129:
                stiffness = fused.K_hat_N_per_m
                covariance = fused.stiffness_variance
                # Compare measured secant stiffness at this operating point.
                target = truth / env.evaluator.stretch_m
                assert stiffness == pytest.approx(target, rel=.15)
            if edge.occluded:
                assert not env.camera_rgb.any() and edge.confidence == 0.
                assert fused.regime is RegimeEstimate.OCCLUDED
                assert (fused.K_hat_N_per_m, fused.stiffness_variance) == (stiffness, covariance)
                # During blackout the same three signed samples are aligned
                # with the last fitted stiffness vs the motor-only prior.
                assert fused.motor_weight == 1. and fused.rgb_weight == 0.
                travel = np.mean(radii[-3:]) - radii[-1]
                correction = (stiffness - motor.K_hat_N_per_m) * travel
                assert fused.tension_hat_N == pytest.approx(motor.tension_hat_N + correction)
                assert rgb.rgb_weight == 0. and rgb.tension_uncertainty_N >= 3.5
                blind_motor_error.append(motor.tension_hat_N - truth)
                blind_oracle_error.append(oracle.tension_hat_N - truth)
        assert env.camera_rgb.shape == (144, 192, 3) and env.camera_rgb.std() > 10.
        assert len(exposures) == 39  # 30 Hz for 1.3 s, including t=0
        assert _rms(displacement) < .001
        assert len(traction) > 50
        assert 0. < _rms(motor_error) < 1.2
        assert _rms(traction) / _rms(motor_error) > 2.
        assert .15 < np.mean(weights) < .65
        assert _rms(fused_error) < _rms(motor_error)
        assert np.mean(covered) >= .90
        assert _rms(blind_motor_error) < 1.2
        assert .003 < _rms(blind_oracle_error) < .025
    finally:
        env.close()


@pytest.mark.parametrize("factor", [2., 3., 5.])
def test_rls_identifies_an_in_episode_step_and_ignores_cached_frames(factor):
    estimator = SensorlessMultimodalEstimator()
    x = .004
    for i in range(200):
        stiffness = 155. * (factor if i >= 100 else 1.)
        obs = sample(.01 * i, x, x * stiffness)
        edge = replace(obs.visual_edge, capture_timestamp_s=.04 * (i // 4))
        result = estimator(replace(obs, visual_edge=edge))
        if i % 4:
            assert result.stiffness_variance == previous.stiffness_variance
            assert result.K_hat_N_per_m == previous.K_hat_N_per_m
        previous = result
    assert result.K_hat_N_per_m == pytest.approx(stiffness, rel=.1)
    estimator.reset()
    assert estimator(sample()).K_hat_N_per_m == 155.


def test_ablation_channel_independence_and_oracle_replay():
    assert StripEstimator is SensorlessMultimodalEstimator
    with pytest.raises(ValueError, match="mode"):
        StripEstimator(mode="typo")
    with pytest.raises(ValueError, match="forgetting"):
        StripEstimator(forgetting_factor=1.)
    obs = sample(stretch=.006, load=2.)
    rgb = StripEstimator(mode="rgb_only")
    altered = replace(obs, joint_effort=np.full(6, np.nan), jaw_effort=np.nan)
    assert rgb(altered) == StripEstimator(mode="rgb_only")(obs)
    motor = StripEstimator(mode="motor_only")
    hidden = replace(obs.visual_edge, occluded=True, confidence=0., stretch_m=np.nan)
    assert motor(replace(obs, visual_edge=hidden)) == StripEstimator(mode="motor_only")(obs)
    oracle = StripEstimator(mode="oracle_dv5", seed=9)
    with pytest.raises(ValueError, match="oracle_tension_N"):
        oracle(obs)
    measured = replace(obs, oracle_tension_N=1.5)
    result = oracle(measured)
    assert result.tension_hat_N != 1.5
    oracle.reset()
    assert oracle(measured) == result


def test_camera_rate_current_spike_and_cached_flow_do_not_fake_a_slip():
    estimator = SensorlessMultimodalEstimator()
    for i in range(12):
        # One transient in the noisy observer and one extrapolated position.
        obs = sample(.01 * i, .005, load=6. if i == 3 else 1.)
        capture = .04 * (i // 4)
        edge = replace(obs.visual_edge, capture_timestamp_s=capture)
        if i == 6:
            edge.edge_pos_m[2] += .002
        assert estimator(replace(obs, visual_edge=edge)).regime == RegimeEstimate.ELASTIC

    # A real jump on the next independent frame still triggers immediately.
    moved = sample(.12, .002, load=.5, tip_travel=.005)
    edge = replace(moved.visual_edge, capture_timestamp_s=.12)
    assert estimator(replace(moved, visual_edge=edge)).regime == RegimeEstimate.SLIP


def test_motor_only_rectifies_after_signed_30_ms_average():
    estimator = SensorlessMultimodalEstimator(mode="motor_only")
    fused = SensorlessMultimodalEstimator()
    reference = GeneralizedMomentumObserver()
    samples = []
    for i, load in enumerate([1., -2., 3., 1., 2.]):
        obs = sample(.01 * i, load=load, tip_travel=i * .0001)
        obs = replace(obs, visual_edge=replace(obs.visual_edge, occluded=True,
                                               capture_timestamp_s=0.))
        reference.update(obs)
        radius = obs.joint_pos[2]
        samples.append((radius, reference.signed_tension_N))
        expected = max(0., np.mean([f + 155. * (r - radius) for r, f in samples[-3:]]))
        assert estimator(obs).tension_hat_N == pytest.approx(expected)
        # With no visual update both channels should align using the prior.
        assert fused(obs).tension_hat_N == pytest.approx(expected)


@pytest.mark.parametrize("mode", ["fused_sensorless", "oracle_dv5"])
def test_loaded_jaw_rebound_preserves_snap_detection(mode):
    estimator = SensorlessMultimodalEstimator(mode=mode)
    pinch = replace(sample(stretch=.008, load=1.5, jaw=.14, jaw_effort=-.06),
                    oracle_tension_N=1.5)
    assert estimator(pinch).contact_detected
    rebound = replace(pinch, timestamp=.01, jaw_vel=1.5)
    assert estimator(rebound).contact_detected
    snap = replace(pinch, timestamp=.02, jaw_pos=.085, jaw_vel=-6., jaw_effort=.003)
    assert estimator(snap).regime is RegimeEstimate.SLIP

    estimator.reset()
    assert estimator(pinch).contact_detected
    opening = replace(rebound, jaw_effort=0.)
    assert estimator(opening).regime is RegimeEstimate.NO_CONTACT
    assert estimator(snap).regime is RegimeEstimate.NO_CONTACT
