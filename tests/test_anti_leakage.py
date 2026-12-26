"""Check the sensing boundary and split integrity without running held-out trials."""
import ast
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from dvrk_tissue_recovery.bench.harness import SCENARIOS, SPLIT_SEEDS, mesh_seeds
from dvrk_tissue_recovery.bench.sweep import _allocation
from dvrk_tissue_recovery.sim.disturbance import TransmissionDisturbance
from dvrk_tissue_recovery.sim.scene import build


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "dvrk_tissue_recovery"
FORBIDDEN_MODULES = {"sim.disturbance", "sim.faults", "bench.harness"}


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
])
def test_import_check_covers_aliases_submodules_and_relative_imports(source):
    assert list(_forbidden_imports(source))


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
