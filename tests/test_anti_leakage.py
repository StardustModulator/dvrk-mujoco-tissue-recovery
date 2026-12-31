"""Check the sensing boundary and split integrity without running held-out trials."""
import ast
from dataclasses import astuple, dataclass, replace
import inspect
from itertools import combinations
import json
from math import isclose
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dvrk_tissue_recovery.bench import harness, integration
from dvrk_tissue_recovery.bench.calibration import (
    CALIBRATION_PATH, FIT_SEEDS, VALIDATION_SEEDS, fit_and_validate, load_calibration, record_sweep,
)
from dvrk_tissue_recovery.bench.harness import SCENARIOS, SPLIT_SEEDS, mesh_seeds
from dvrk_tissue_recovery.bench.sweep import _allocation
from dvrk_tissue_recovery.contracts import FaultSpec
from dvrk_tissue_recovery.control import registration as registration_module
from dvrk_tissue_recovery.perception import (
    FrictionModel, GeneralizedMomentumObserver, freespace_residual_N, freespace_sweep,
    identify_friction_from_freespace,
)
from dvrk_tissue_recovery.perception import estimator as estimator_module, observer as observer_module
from dvrk_tissue_recovery.sim import DVRKTissueEnv, disturbance as plant_module, runner as runner_module
from dvrk_tissue_recovery.sim.disturbance import AXIAL, PLANT_MODELS, TransmissionDisturbance
from dvrk_tissue_recovery.sim.scene import build


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "dvrk_tissue_recovery"
# Whole packages, so a new simulator or benchmark module is covered on arrival.
FORBIDDEN_MODULES = {"sim", "bench", "mujoco"}


def _imports(tree):
    """Include the module and imported names, even for local or relative imports."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            yield node.lineno, module
            for alias in node.names:
                yield node.lineno, f"{module}.{alias.name}"
        elif isinstance(node, ast.Call) and node.args:
            called = getattr(node.func, "attr", getattr(node.func, "id", None))
            target = node.args[0]
            if called in ("__import__", "import_module") and isinstance(target, ast.Constant):
                yield node.lineno, str(target.value).lstrip(".")


def _forbidden_imports(source):
    for line, name in _imports(ast.parse(source)):
        if any(f".{module}." in f".{name}." for module in FORBIDDEN_MODULES):
            yield line, name


@pytest.mark.parametrize("source", [
    "import os, dvrk_tissue_recovery.sim.disturbance as plant",
    "from dvrk_tissue_recovery.sim.faults import BenchmarkFault",
    "from ..bench import harness as hidden",
    "def nested():\n    from ..sim import faults",
    "from ..sim.disturbance import *",
    "from .. import sim",
    "from ..sim import scene",
    "import mujoco as mj",
    "import importlib\nimportlib.import_module('..sim.disturbance', __package__)",
])
def test_import_check_covers_aliases_submodules_and_relative_imports(source):
    assert list(_forbidden_imports(source))


def test_import_check_allows_contracts_and_similar_names():
    allowed = "from ..contracts import FaultSpec\nimport simulation\nfrom .benchmarks import x"
    assert not list(_forbidden_imports(allowed))


@pytest.mark.parametrize("folder", ["perception", "control"])
def test_no_plant_parameters_or_benchmark_imports(folder):
    paths = sorted((PACKAGE / folder).rglob("*.py"))
    assert paths
    for path in paths:
        assert not list(_forbidden_imports(path.read_text())), path


def test_control_contains_no_generator_bound():
    for path in (PACKAGE / "control").rglob("*.py"):
        source = path.read_text()
        assert ".00032" not in source, path
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Constant):
                assert node.value != 3.2e-4, (path, node.lineno)


def test_no_standards_claims():
    # Assemble the excluded identifier so this test is also scanned.
    identifier = "-".join(("80601", "2", "77")).encode()
    binary = {".obj", ".stl", ".png", ".mp4", ".pyc", ".jpg", ".gif", ".npz", ".woff2"}
    for folder in ("src", "tests", "docs"):
        for path in (ROOT / folder).rglob("*"):
            if path.is_file() and path.suffix.lower() not in binary:
                assert identifier not in path.read_bytes(), path


def test_four_seed_sets_are_pairwise_disjoint():
    assert SPLIT_SEEDS == {
        "dev": {"fast": (1000, 80), "hires": (5000, 24)},
        "test": {"fast": (3000, 160), "hires": (7000, 80)},
    }
    # Both retired v3 test blocks remain excluded, including CLI overrides.
    sets = [set(range(2000, 2160)), set(range(6000, 6080))]
    for split, allocation in SPLIT_SEEDS.items():
        assert _allocation(split) == allocation
        for mesh, (base, n) in allocation.items():
            assert n % len(SCENARIOS) == 0
            seeds = set(mesh_seeds(mesh, n, base))
            assert seeds == set(range(base, base + n))
            sets.append(seeds)
    assert all(a.isdisjoint(b) for a, b in combinations(sets, 2))
    assert _allocation("dev", 2, 1, 1005) == {"fast": (1005, 2), "hires": (5005, 1)}
    with pytest.raises(ValueError, match="split"):
        _allocation("dev", 2, 1, 1999)
    with pytest.raises(ValueError, match="split"):
        _allocation("dev", seed=SPLIT_SEEDS["test"]["fast"][0])
    for split in SPLIT_SEEDS:
        with pytest.raises(ValueError, match="split"):
            _allocation(split, seed=2000)
        with pytest.raises(ValueError, match="split"):
            _allocation(split, fast=1001)


def test_transmission_reset_varies_by_seed_and_does_not_compound():
    model = build(tissue_mode="fast")
    drives = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    disturbance = TransmissionDisturbance(model, seed=1000)

    def snapshot(seed):
        disturbance.reset(seed)
        velocity = np.full(len(drives), .01)
        return (model.dof_frictionloss[drives].copy(), model.dof_damping[drives].copy(),
                np.stack([disturbance.load(velocity) for _ in range(10)]),
                disturbance.sample(np.zeros(len(drives))))

    first, second = snapshot(1000), snapshot(1001)
    for a, b in zip(first, second, strict=True):
        assert not np.array_equal(a, b)
    for seed, expected in ((1001, second), (1000, first), (1000, first)):
        for actual, initial in zip(snapshot(seed), expected, strict=True):
            np.testing.assert_array_equal(actual, initial)


# --- Inverse crime: the v5 observer may share neither numbers nor formulas with the plant.

# 0, 1, 2 and 1/2 carry no information. The nominal moving mass is rigid-body
# data that the pre-registration assigns to both sides, not a friction constant.
UNINFORMATIVE = {0., .5, 1., 2.}
RIGID_BODY = {.22}
# The only code allowed to repeat v4 plant constants, and never used in v5.
LEGACY_SCOPES = {"LegacyFriction", "CURRENT_STD_N", "TRANSMISSION_UNCERTAINTY_N"}


def _scopes(module):
    """Top-level definitions by name. Assignments use their target's name."""
    tree = ast.parse(Path(module.__file__).read_text())
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            yield node.name, node
        elif isinstance(node, ast.Assign):
            yield node.targets[0].id, node


def _numbers(*nodes):
    return {abs(float(n.value)) for node in nodes for n in ast.walk(node)
            if isinstance(n, ast.Constant) and type(n.value) in (int, float)} - UNINFORMATIVE


def _v5_friction_scopes():
    """Everything between the fitted model and its use, except the observer's filter."""
    names = {"FrictionModel", "identify_friction_from_freespace", "_cable_history", "_predict",
             "_unloaded"}
    found = {name: node for name, node in _scopes(observer_module) if name in names}
    assert set(found) == names
    return found


def _plant_numbers():
    return _numbers(ast.parse(Path(plant_module.__file__).read_text())) - RIGID_BODY


def _shared(numbers, others):
    return {a for a in numbers for b in others if isclose(a, b, rel_tol=1e-6)}


def _inlined(tree):
    """Replace local names by what they were assigned, so a split formula reads as one."""
    class Inline(ast.NodeTransformer):
        def __init__(self):
            self.values = {}

        def visit_FunctionDef(self, node):
            outer, self.values = self.values, {}
            node.body = [self.visit(statement) for statement in node.body]
            self.values = outer
            return node

        def visit_Assign(self, node):
            node.value = self.visit(node.value)
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                self.values[node.targets[0].id] = node.value
            return node

        def visit_Name(self, node):
            value = self.values.get(node.id) if isinstance(node.ctx, ast.Load) else None
            # Bound the growth of names that are updated in a loop.
            return value if value is not None and len(ast.dump(value)) < 4000 else node

    return Inline().visit(ast.parse(ast.unparse(tree)))


def _curve_shapes(*nodes):
    """Speed curves mixing exp and tanh. Names, attributes and numbers are one token."""
    class Erase(ast.NodeTransformer):
        def visit_Name(self, node):
            return ast.Name("x")

        def visit_Constant(self, node):
            # An exponent is part of the shape. A fitted scale is not.
            return ast.Constant(2) if node.value == 2 else ast.Name("x")

        def visit_Attribute(self, node):
            return ast.Name("x")

        def visit_Subscript(self, node):
            return ast.Name("x")

        def visit_Call(self, node):
            name = getattr(node.func, "attr", getattr(node.func, "id", "f"))
            return ast.Call(ast.Name(name), [self.visit(a) for a in node.args], [])

    shapes = set()
    for node in map(_inlined, nodes):
        for expression in ast.walk(node):
            if isinstance(expression, ast.BinOp):
                calls = {getattr(c.func, "attr", getattr(c.func, "id", None))
                         for c in ast.walk(expression) if isinstance(c, ast.Call)}
                if {"exp", "tanh"} <= calls:
                    copy = ast.parse(ast.unparse(expression), mode="eval").body
                    shapes.add(ast.dump(Erase().visit(copy)))
    return shapes


def test_v5_observer_copies_no_plant_friction_constant():
    plant = _plant_numbers()
    assert {.45, .38, .27, .09, .83, .00025, .89} <= plant
    for name, node in _v5_friction_scopes().items():
        assert not _shared(_numbers(node) - RIGID_BODY, plant), name
        # Nor may it reach the v4 constants by name.
        used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        assert "LegacyFriction" not in used and "CURRENT_STD_N" not in used, name
    # The check has teeth. The legacy scope repeats the matched plant.
    legacy = dict(_scopes(observer_module))["LegacyFriction"]
    assert {.45, .38, .27, .09, .008, .003, .00025, 3.} <= _shared(_numbers(legacy), plant)


def test_v5_observer_repeats_no_seal_drag_formula():
    plant = _curve_shapes(ast.parse(Path(plant_module.__file__).read_text()))
    scopes = dict(_scopes(observer_module))
    assert plant and plant & _curve_shapes(scopes["LegacyFriction"])
    # The v5 bump is a different curve, and the check does see it.
    v5 = _curve_shapes(*_v5_friction_scopes().values())
    assert v5 and not plant & v5
    # Neither splitting the plant's formula nor naming its constants hides it.
    copied = ast.parse("""
def losses(self, v):
    direction = tanh(v / self.smoothing)
    bump = self.seal * exp(-(v / self.speed)**2)
    return self.preload + (self.constant + bump) * direction
""")
    assert plant & _curve_shapes(copied)
    # Same rule for any other perception module that might grow its own curve.
    for path in (PACKAGE / "perception").rglob("*.py"):
        if path.name != "observer.py":
            assert not plant & _curve_shapes(ast.parse(path.read_text())), path


def test_legacy_constants_stay_inside_their_scope():
    assert LEGACY_SCOPES <= set(dict(_scopes(observer_module)))
    for name, node in _scopes(observer_module):
        if name not in LEGACY_SCOPES:
            assert not _shared(_numbers(node), {.89, .38, .45, .27, .09, .00025}), name
    source = Path(estimator_module.__file__).read_text()
    assert "CURRENT_STD_N" not in source and "TRANSMISSION_UNCERTAINTY_N" not in source


def _fitted(**changes):
    return replace(FrictionModel(-.1, .7, .4, .2, 5., .0002, .0015, .004, .8), **changes)


def test_calibrated_observer_never_reads_the_v4_constants(monkeypatch):
    def poisoned(*args, **kwargs):
        raise AssertionError("v4 friction constants used by a v5 observer")

    rig = _InsertionRig("mismatched")
    run = freespace_sweep(rig, 0, speeds_mps=(.01,), stroke_m=.002)
    expected = [GeneralizedMomentumObserver(observer_mode="legacy").update(o) for o in run[:1]]
    assert expected
    monkeypatch.setattr(observer_module.LegacyFriction, "losses", poisoned)
    monkeypatch.setattr(observer_module.LegacyFriction, "advance", poisoned)
    monkeypatch.setattr(observer_module, "CURRENT_STD_N", float("nan"))
    monkeypatch.setattr(plant_module, "TransmissionDisturbance", poisoned)
    friction = identify_friction_from_freespace([run])
    for mode in ("calibrated", "mismatched"):
        observer = GeneralizedMomentumObserver(observer_mode=mode, friction=friction)
        assert observer.current_std_N == friction.current_std_N
        assert np.isfinite([observer.update(o) for o in run]).all()
    with pytest.raises(AssertionError, match="v4 friction"):
        legacy = GeneralizedMomentumObserver()
        [legacy.update(o) for o in run]


def test_observer_modes_need_the_right_friction_model():
    friction = _fitted()
    calibrated = GeneralizedMomentumObserver(observer_mode="calibrated", friction=friction)
    broken = GeneralizedMomentumObserver(observer_mode="mismatched", friction=friction)
    assert calibrated.friction is friction and calibrated.viscous_Ns_per_m == 0.
    assert broken.friction.preload_N == broken.friction.seal_N == broken.friction.offset_N == 0.
    assert broken.transmission_uncertainty_N == friction.uncertainty_N  # and it does not admit it
    for mode, model in (("calibrated", None), ("mismatched", None), ("legacy", friction),
                        ("other", friction)):
        with pytest.raises(ValueError):
            GeneralizedMomentumObserver(observer_mode=mode, friction=model)
    for bad in (dict(takeup_m=0.), dict(coulomb_N=-.1), dict(viscous_Ns_per_m=np.nan)):
        with pytest.raises(ValueError):
            _fitted(**bad)


# --- Free-space calibration.

class _InsertionRig:
    """The insertion drive alone, with the real disturbance and a position servo.

    Shares only the CRTK commands with DVRKTissueEnv, so it also shows that the
    fit needs nothing else from an environment.
    """

    dt, mass, kp, kv = .0005, .3, 5000., 60.

    def __init__(self, plant_model):
        self.model = SimpleNamespace(
            opt=SimpleNamespace(timestep=self.dt), jnt_dofadr=np.arange(8),
            actuator_trnid=np.column_stack((np.arange(8), np.full(8, -1))),
            dof_frictionloss=np.zeros(8), dof_damping=np.full(8, 2.))
        self.plant = TransmissionDisturbance(self.model, plant_model=plant_model)

    def reset(self, *, seed):
        self.plant.reset(seed)
        self.t, self.q, self.v, self.goal, self.motor = 0., .12, 0., .12, 0.
        return self._observe(.24)

    def step_cartesian_velocity(self, velocity, jaw):
        for _ in range(20):
            self.goal += velocity[2] * self.dt
            shaft = self.plant.transmit(np.array([0., 0., self.goal, 0., 0., 0., 0., 0.]))[AXIAL]
            self.motor = self.kp * (shaft - self.q) - self.kv * self.v
            loss = self.plant.load(np.array([0., 0., self.v, 0., 0., 0., 0., 0.]))[AXIAL]
            loss += self.model.dof_damping[AXIAL] * self.v
            loss += self.model.dof_frictionloss[AXIAL] * np.tanh(self.v / 1e-4)
            self.v += self.dt * (self.motor - loss) / self.mass
            self.q += self.dt * self.v
            self.t += self.dt
        return self._observe(jaw)

    def _observe(self, jaw):
        effort = np.zeros(8)
        effort[AXIAL] = self.motor
        pose = np.eye(4)
        pose[2, 3] = self.q
        return SimpleNamespace(
            timestamp=self.t, joint_pos=np.array([0., 0., self.q, 0., 0., 0.]),
            joint_vel=np.array([0., 0., self.v, 0., 0., 0.]),
            joint_effort=self.plant.sample(effort)[:6], ee_pose=pose, jaw_pos=jaw)


SHORT_SWEEP = dict(speeds_mps=(.002, .005, .02), stroke_m=.003)


def test_calibration_recovers_a_known_plant_from_observations_alone():
    """Synthetic effort from the observer's own family, so the answer is known."""
    truth = _fitted(current_std_N=.3)
    rng = np.random.default_rng(3)
    rig = _InsertionRig("matched")
    runs = []
    for seed in range(4):
        run = freespace_sweep(rig, seed, **SHORT_SWEEP)
        cable = 0.
        for last, obs in zip([run[0], *run[:-1]], run):
            speed = float(obs.joint_vel[2])
            cable = truth.advance(cable, float(obs.joint_pos[2] - last.joint_pos[2]), speed)
            obs.joint_effort = np.zeros(6)
            obs.joint_effort[2] = truth.losses(cable, speed) + rng.normal(0., .3)
        runs.append(run)
    fit = identify_friction_from_freespace(runs, mass_kg=0., gravity_compensation=1.)
    assert fit.current_std_N == pytest.approx(.3, rel=.05)
    # Compare predictions. Individual terms trade off within the noise.
    speeds = np.r_[-np.geomspace(.02, .002, 9), np.geomspace(.002, .02, 9)]
    for cable in (-1., 1.):
        error = [fit.losses(cable, v) - truth.losses(cable, v) for v in speeds
                 if np.sign(v) == cable]
        assert np.max(np.abs(error)) < .1


def test_calibration_rejects_loaded_one_way_or_disordered_runs():
    run = freespace_sweep(_InsertionRig("mismatched"), 0, speeds_mps=(.01,), stroke_m=.002)
    fit = identify_friction_from_freespace
    assert isinstance(fit([run]), FrictionModel)
    closed = [*run[:-1], SimpleNamespace(**{**vars(run[-1]), "jaw_pos": .05})]
    for bad, message in (([closed], "open jaws"), ([run[:len(run) // 2]], "both directions"),
                         ([run[::-1]], "timestamps"), ([], "at least one"), ([run[:1]], "at least two")):
        with pytest.raises(ValueError, match=message):
            fit(bad)
    with pytest.raises(TypeError, match="sweep options"):
        fit([run], stroke_m=.01)


def test_calibration_reduces_unloaded_residual_on_the_mismatched_plant():
    """Fit and score on disjoint installations of the LuGre plant.

    One model serves every installation, so their spread bounds the gain. Over
    six splits of 60 seeds it was 8-19% against the v4 constants.
    """
    rig = _InsertionRig("mismatched")
    friction = identify_friction_from_freespace(rig, seeds=range(10), **SHORT_SWEEP)
    runs = [freespace_sweep(rig, seed, **SHORT_SWEEP) for seed in range(20, 30)]
    noise = friction.current_std_N
    assert noise == pytest.approx(rig.plant._current_std[AXIAL], rel=.1)
    calibrated, legacy, broken = (freespace_residual_N(runs, f, current_std_N=noise)
                                  for f in (friction, None, friction.broken()))
    assert calibrated < .95 * legacy and legacy < broken


def test_calibration_runs_on_the_simulated_arm():
    """The full MuJoCo plant through its CRTK commands, on burned development seeds."""
    sweep = dict(speeds_mps=(.005, .02), stroke_m=.003)
    runs = [record_sweep("mismatched", "fast", seed, **sweep) for seed in (1000, 1001, 1002)]
    friction, residual = fit_and_validate(runs[:2], runs[2:])
    assert residual["calibrated_N"] < residual["v4_constants_N"]
    assert friction.uncertainty_N >= observer_module.TRANSMISSION_UNCERTAINTY_N
    assert .7 < friction.current_std_N < 1.1


def test_frozen_calibration_is_a_fit_with_registered_provenance():
    report = json.loads(CALIBRATION_PATH.read_text())
    assert report["plant_model"] == "mismatched"
    assert FIT_SEEDS == {"fast": range(4000, 4040)}
    assert VALIDATION_SEEDS == {"fast": range(4040, 4060), "hires": range(4500, 4520)}
    for name, split in (("fit_seeds", FIT_SEEDS), ("validation_seeds", VALIDATION_SEEDS)):
        assert report[name] == {mesh: [s.start, s.stop - 1] for mesh, s in split.items()}
    residual = report["validation_residual"]
    assert residual["calibrated_N"] < residual["v4_constants_N"]
    friction = load_calibration()
    assert friction == FrictionModel(**report["friction"])
    assert friction.uncertainty_N == max(.60, residual["calibrated_N"])
    fitted = {abs(x) for x in astuple(friction)[:-1]}
    assert not _shared(fitted, _plant_numbers())
    with pytest.raises(ValueError, match="matched"):
        load_calibration("matched")
    with pytest.raises(ValueError, match="matched"):
        integration.run_integrated_factorial(1, policy=object(), plant_model="matched")
    assert integration.PLANT_CONDITIONS == {
        "matched": ("matched", "legacy"), "mismatched": ("mismatched", "calibrated"),
        "mismatched_uncalibrated": ("mismatched", "legacy")}


def test_default_factorial_runs_the_primary_plant_and_observer(monkeypatch):
    """Check the objects that ran, since `extra` only repeats the arguments."""
    built = []
    for name in ("TissueEnvironment", "estimator_factory"):
        original = getattr(integration, name)

        def record(*args, original=original, **kwargs):
            built.append(original(*args, **kwargs))
            return built[-1]

        monkeypatch.setattr(integration, name, record)
    row, = integration.run_integrated_factorial(
        1, policy=object(), scenarios=("nominal",), methods=("sensorless_cbf_recovery",),
        regrasp_modes=("staged",), duration_s=.03)
    estimate, adapter = built
    observer = estimate.__self__.observer
    assert adapter.env.disturbance.plant_model == row.extra["plant_model"] == "mismatched"
    assert observer.observer_mode == row.extra["observer_mode"] == "calibrated"
    assert observer.friction == load_calibration()


# --- Online vessel registration may use pixels and the camera calibration only.

TRUE_POSE = {"geom_xpos", "geom_xmat", "geom_pos", "vessel_shift_xyz_m", "vessel_shift_m",
             "nogo_center_m", "nogo_clearance_m", "min_clearance_m", "oracle_vessel_center_m", "evaluator"}


@dataclass(frozen=True)
class _MovedVessel(FaultSpec):
    vessel_shift_xyz_m: tuple[float, float, float] = (0., 0., 0.)


def _names(node):
    """Attributes, names, keywords and strings, which also covers getattr."""
    for n in ast.walk(node):
        if isinstance(n, ast.Attribute):
            yield n.attr
        elif isinstance(n, ast.Name):
            yield n.id
        elif isinstance(n, ast.keyword) and n.arg:
            yield n.arg
        elif isinstance(n, ast.Constant) and isinstance(n.value, str):
            yield n.value


def test_no_registration_source_names_the_true_vessel_pose():
    for path in (PACKAGE / "perception").rglob("*.py"):
        assert TRUE_POSE.isdisjoint(_names(ast.parse(path.read_text()))), path
    # Only the oracle branch of one control module may name the instrument.
    for path in (PACKAGE / "control").rglob("*.py"):
        used = TRUE_POSE & set(_names(ast.parse(path.read_text())))
        assert used <= ({"oracle_vessel_center_m"} if path.stem == "registration" else set()), path
    runner = {n.name: n for n in ast.walk(ast.parse(Path(runner_module.__file__).read_text()))
              if isinstance(n, ast.FunctionDef)}
    for name in ("_vision", "_render_sensor", "_registration", "_observe"):
        assert TRUE_POSE.isdisjoint(_names(runner[name])), name
    assert "oracle_vessel_center_m" in set(_names(runner["_publish_observation"]))


def test_online_registration_follows_the_pixels_and_not_the_simulator(monkeypatch):
    """Show the tracker one vessel while the simulator holds another."""
    shown, actual = np.array([.0012, 0., .0004]), np.array([-.0010, 0., -.0008])
    env = DVRKTissueEnv(track_vessel=True)
    try:
        def observe(shift):
            env.reset(_MovedVessel(seed=4000, vessel_shift_xyz_m=tuple(shift)))
            return [env.step_cartesian_velocity(np.zeros(3), .24).vessel for _ in range(8)]

        frames, render = [], env._render_sensor
        monkeypatch.setattr(env, "_render_sensor",
                            lambda **kwargs: frames.append(render(**kwargs).copy()) or frames[-1])
        honest = observe(shown)
        # Replay those exact pixels with the vessel somewhere else, and with every
        # privileged pose and score made unreadable at the moment of sensing.
        replay = iter(frames)
        zone = np.append(env.faults._vessel, env.model.geom("no_go").id)

        def replayed(**kwargs):
            env.data.geom_xpos[zone] = np.nan
            return next(replay)

        monkeypatch.setattr(env, "_render_sensor", replayed)
        monkeypatch.setattr(env.evaluator, "_clearance", lambda: 1.)
        misled = observe(actual)
        for a, b in zip(honest, misled, strict=True):
            np.testing.assert_array_equal(a.center_m, b.center_m)
            assert (a.std_m, a.confidence) == (b.std_m, b.confidence)
        error = misled[-1].center_m - registration_module.NOMINAL_CENTER_M - shown
        assert np.hypot(error[0], error[2]) < .00035
    finally:
        env.close()


def test_only_the_oracle_flag_publishes_the_true_vessel_pose():
    fault = _MovedVessel(seed=4000, vessel_shift_xyz_m=(.001, 0., 0.))
    for mode in registration_module.REGISTRATION_MODES:
        adapter = integration.TissueEnvironment(fault, .05, registration_mode=mode)
        try:
            obs = adapter.reset().obs
            assert (obs.vessel is not None) == (mode == "rgb_online"), mode
            assert (obs.oracle_vessel_center_m is not None) == (mode == "oracle_pose"), mode
            if mode == "oracle_pose":
                np.testing.assert_allclose(
                    obs.oracle_vessel_center_m - registration_module.NOMINAL_CENTER_M,
                    fault.vessel_shift_xyz_m, atol=1e-9)
        finally:
            adapter.close()


# --- Plant draws must say nothing about fault draws.

# Reserved in the pre-registration for draws only. Nothing here is simulated.
DRAW_IDS = range(100_000, 102_000)


def _v5_fault_draws(monkeypatch):
    """Every number that any v5 family draws, and the size and direction of its shift."""
    monkeypatch.setattr(harness, "v5_mesh_seeds", lambda mesh, n, seed: range(seed, seed + n))
    columns = {}
    for name, fault in harness.generate_v5_scenarios(len(DRAW_IDS), DRAW_IDS.start):
        row = {k: v for k, v in vars(fault).items() if type(v) in (int, float) and k != "seed"}
        x, y, z = fault.vessel_shift_xyz_m
        row.update(shift=np.linalg.norm([x, y, z]), across=np.hypot(x, z), along=y, angle=np.arctan2(z, x))
        for field, value in row.items():
            columns.setdefault(f"{name}.{field}", []).append(value)
    return {k: np.array(v) for k, v in columns.items() if np.ptp(v) > 0}


def test_v5_faults_are_independent_of_every_plant(monkeypatch):
    faults = _v5_fault_draws(monkeypatch)
    assert {"material_ood.thickness_scale", "creep_stick_slip.creep_freq_hz", "vessel_shift.along",
            "partial_bite_loss.bite_loss_grip", "blackout.occlusion_duration_s"} <= set(faults)
    for plant_model in PLANT_MODELS:
        plant = _plant_draws(plant_model)
        table = np.corrcoef([*faults.values(), *plant.values()])[:len(faults), len(faults):]
        assert np.abs(table).max() < .1, plant_model


def _fault_draws(monkeypatch):
    monkeypatch.setattr(harness, "mesh_seeds", lambda mesh, n, seed: range(seed, seed + n))
    columns = {}
    for name, fault in harness.generate_scenarios(len(DRAW_IDS), DRAW_IDS.start):
        x, _, z = fault.vessel_shift_xyz_m
        for field, value in dict(
                young=fault.young_scale, slip_time=fault.wet_slip_time_s, mu=fault.wet_slip_mu,
                onset=fault.occlusion_start_s, blackout=fault.occlusion_duration_s,
                shift=np.hypot(x, z), angle=np.arctan2(z, x)).items():
            columns.setdefault(f"{name}.{field}", []).append(value)
    return {k: np.array(v) for k, v in columns.items() if np.ptp(v) > 0}


def _plant_draws(plant_model):
    rig = _InsertionRig(plant_model)
    columns = {}
    for seed in DRAW_IDS:
        rig.plant.reset(seed)
        p, m = rig.plant, rig.model
        row = dict(coulomb=m.dof_frictionloss[0], viscous=m.dof_damping[0], preload=p._cable_preload[0],
                   takeup=p._cable_takeup[0], seal=p._seal_scale, breakaway=p._breakaway_N,
                   breakaway_size=abs(p._breakaway_N), drift=p._drift_N, drift_size=abs(p._drift_N),
                   noise=p.sample(np.zeros(8))[AXIAL])
        if p.insertion is not None:
            for name, value in vars(p.insertion).items():
                if name == "seal_N":
                    row.update(seal_down=value[0], seal_up=value[1])
                elif name not in ("dt", "deflection", "shaft_command", "seal_curve"):
                    # `viscous` above is the scale of the other seven drives.
                    row["lugre_viscous" if name == "viscous" else name] = value
        for name, value in row.items():
            columns.setdefault(name, []).append(value)
    return {k: np.array(v) for k, v in columns.items() if np.ptp(v) > 0}


def test_plant_stream_is_independent_of_the_fault_stream(monkeypatch):
    faults = _fault_draws(monkeypatch)
    assert len(faults) >= 12
    correlation = {}
    for plant_model in PLANT_MODELS:
        plant = _plant_draws(plant_model)
        table = np.corrcoef([*faults.values(), *plant.values()])[:len(faults), len(faults):]
        correlation[plant_model] = dict(zip(((f, p) for f in faults for p in plant), table.flat))
    assert max(map(abs, correlation["mismatched"].values())) < .1
    # The v4 stream fails the same check, exactly as the pre-registration says.
    for pair in (("friable_yield.young", "coulomb"), ("wet_slip.slip_time", "viscous"),
                 ("wet_slip.mu", "preload"), ("transient_occlusion.onset", "takeup")):
        assert correlation["matched"][pair] == pytest.approx(1.), pair


def test_mismatched_parameters_vary_independently_and_replay():
    plant = _plant_draws("mismatched")
    names = ["sliding_N", "stribeck_mps", "seal_down", "seal_up", "seal_speed_mps", "seal_power",
             "backlash_m", "lugre_viscous"]
    off_diagonal = np.corrcoef([plant[n] for n in names]) - np.eye(len(names))
    assert np.max(np.abs(off_diagonal)) < .1
    rig = _InsertionRig("mismatched")
    first, other, again = (freespace_sweep(rig, seed, speeds_mps=(.01,), stroke_m=.001)
                           for seed in (0, 1, 0))
    efforts = [[o.joint_effort[2] for o in run] for run in (first, other, again)]
    assert efforts[0] == efforts[2] != efforts[1]


def test_mismatched_friction_weakens_hysteretically_with_backlash_and_asymmetry():
    insertion = plant_module.LuGreInsertion(np.random.default_rng(0), .0005)

    def steady(v):
        for _ in range(4000):
            force = insertion.load(v)
        return force - insertion.viscous * v - insertion.seal(v)

    slow, fast = steady(insertion.stribeck_mps / 5), steady(insertion.stribeck_mps * 8)
    assert slow > 1.1 * fast and fast == pytest.approx(insertion.sliding_N)
    # The bristles remember the direction after a stop and need travel to reverse.
    assert insertion.load(0.) == pytest.approx(insertion.sliding_N)
    assert insertion.load(-.001) - insertion.seal(-.001) > 0. > steady(-.01)
    up, down = insertion.seal(.02), insertion.seal(-.02)
    assert up > 0. > down and abs(up + down) > .01
    curve = [insertion.seal(v) for v in np.linspace(0., .1, 50)]
    assert np.all(np.diff(curve) > 0.) and curve[-1] < insertion.seal_N[1]

    width = insertion.backlash_m
    insertion.shaft_command = None
    assert insertion.transmit(0.) == 0.
    assert insertion.transmit(.4 * width) == 0.
    assert insertion.transmit(width) == pytest.approx(width / 2)
    assert insertion.transmit(.2 * width) == pytest.approx(width / 2)  # slack on reversal
    assert insertion.transmit(-width) == pytest.approx(-width / 2)
    # Direct effort commands bypass the position drive.
    plant = _InsertionRig("mismatched").plant
    command = np.arange(8.)
    assert plant.transmit(command, position_mode=False) is command
    assert _InsertionRig("matched").plant.transmit(command) is command
    with pytest.raises(ValueError, match="plant_model"):
        _InsertionRig("other")


# --- No controller threshold may sit on a fault-generator boundary.

class _RecordBounds:
    """Pass draws through while keeping every uniform bound, however it was computed."""

    def __init__(self, rng, bounds):
        self._rng, self._bounds = rng, bounds

    def uniform(self, low=0., high=1., size=None):
        self._bounds.update(np.ravel([low, high]).tolist())
        return self._rng.uniform(low, high, size)

    def __getattr__(self, name):
        return getattr(self._rng, name)


def _generator_bounds(monkeypatch, generator):
    bounds = set()
    default_rng = np.random.default_rng
    with monkeypatch.context() as patch:
        patch.setattr(np.random, "default_rng", lambda seed=None: _RecordBounds(default_rng(seed), bounds))
        assert list(generator(1))
    assert bounds, f"{generator.__name__} draws nothing through np.random.default_rng().uniform"
    return bounds


def _thresholds():
    """Read the live controllers and the slip detector's own scales."""
    found = {}
    for method in harness.FACTORIAL_METHODS:
        control = integration.controller_factory(method)
        shared = control.supervisor
        found.update({
            f"{method} blackout timer": shared.occlusion_timeout_s,
            f"{method} vessel reserve": shared.qp.nogo_reserve_m})
    found.update({"wide vessel reserve": registration_module.WIDE_RESERVE_M,
                  "online vessel reserve limit": registration_module.MAX_ONLINE_RESERVE_M})
    tracker = ast.parse(inspect.getsource(estimator_module._GraspTracker))
    scales = {node.right.value for assign in ast.walk(tracker) if isinstance(assign, ast.Assign)
              and getattr(assign.targets[0], "id", None) == "relative_motion"
              for node in ast.walk(assign.value) if isinstance(node, ast.BinOp)
              and isinstance(node.op, ast.Div) and isinstance(node.right, ast.Constant)}
    assert scales == {.08, .0016, .01, .001}
    found.update({f"slip scale {x}": x for x in scales})
    return found


def _collisions(bounds, thresholds):
    return {name for name, value in thresholds.items()
            if any(isclose(value, abs(b), rel_tol=1e-6) for b in bounds)}


def _fault_generators():
    """Every benchmark function that builds a fault, whatever it is called."""
    for path in sorted((PACKAGE / "bench").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.FunctionDef) and any(
                    isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", None))
                    == "BenchmarkFault" for n in ast.walk(node)):
                yield path.stem, node.name


def test_no_threshold_equals_a_v5_fault_boundary(monkeypatch):
    thresholds = _thresholds()
    # A new generator must be listed, so it cannot skip the check below.
    registered = {(g.__module__.rsplit(".", 1)[-1], g.__name__)
                  for g in harness.FAULT_GENERATORS.values()}
    assert set(_fault_generators()) == registered
    for version, generator in harness.FAULT_GENERATORS.items():
        bounds = _generator_bounds(monkeypatch, generator)
        if version == "v4":
            # Frozen and disclosed: 0.70 s was the timer and the label at the v4 tag.
            assert .70 in bounds and _collisions(bounds, {"v4 timer": .70})
        assert not _collisions(bounds, thresholds), version


def test_threshold_check_sees_named_and_derived_bounds(monkeypatch):
    from dvrk_tissue_recovery.control.recovery import BLACKOUT_TIMEOUT_S

    def generator(n):
        rng = np.random.default_rng([n, 2])
        yield rng.uniform(.3, BLACKOUT_TIMEOUT_S), rng.uniform(-.0005, .0016 / 2)

    hits = _collisions(_generator_bounds(monkeypatch, generator), _thresholds())
    assert len(hits) == 2 * len(harness.FACTORIAL_METHODS)
    assert not _collisions({.71, .00052, .0011}, _thresholds())
