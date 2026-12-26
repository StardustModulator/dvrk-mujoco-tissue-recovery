"""Exercise the built distribution without inheriting an editable source tree."""
from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess
import sys


def test_installed_wheel_loads_models(tmp_path):
    root = Path(__file__).resolve().parents[1]
    project = tmp_path / "project"
    shutil.copytree(root / "src", project / "src",
                    ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    for name in ("pyproject.toml", "README.md", "LICENSE", "NOTICE"):
        shutil.copy2(root / name, project)
    if find_spec("pip") is not None:
        installer = [sys.executable, "-I", "-m", "pip"]
        build = [*installer, "wheel", "--no-index", "--no-deps", "--no-build-isolation"]
    else:
        installer = ["uv", "pip"]
        build = ["uv", "build", "--wheel", "--python", sys.executable,
                 "--no-build-isolation", "--out-dir", str(tmp_path)]
    subprocess.run([*build, str(project)], cwd=tmp_path, check=True)
    wheel, = tmp_path.glob("*.whl")
    target = tmp_path / "installed"
    subprocess.run([*installer, "install", "--no-index", "--no-deps", "--target", str(target),
                    str(wheel)], cwd=tmp_path, check=True)
    # A stray editable install or PYTHONPATH must not mask an incomplete wheel.
    smoke = """
from importlib.metadata import distribution
from importlib.resources import files
from importlib.util import find_spec
import json
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
import mujoco
import dvrk_tissue_recovery
from dvrk_tissue_recovery import DVRKTissueEnv, Specimen, Trial
from dvrk_tissue_recovery.assets import ASSET_DIR, PSM_CLASSIC, asset_paths
from dvrk_tissue_recovery.bench.harness import METHODS, SCENARIOS, generate_scenarios
from dvrk_tissue_recovery.bench.integration import controller_factory, estimator_factory
from dvrk_tissue_recovery.sim import inspect_arm
from dvrk_tissue_recovery.sim.arm import equality_counts

dist = distribution("dvrk-mujoco-tissue-recovery")
assert any(f.name == "NOTICE" for f in dist.files)
assert all("osqp" not in dep.lower() for dep in dist.requires)
assert Path(dvrk_tissue_recovery.__file__).resolve().is_relative_to(sys.argv[1])
assert ASSET_DIR.resolve().is_relative_to(sys.argv[1])
assert files("dvrk_tissue_recovery.assets") / "scene.xml" == asset_paths()["scene"]
assert all(path.is_file() for path in asset_paths().values())
for legacy in ("arm", "scene", "trial", "control.baselines"):
    assert find_spec(f"dvrk_tissue_recovery.{legacy}") is None
for source in json.loads((ASSET_DIR / "meshes.json").read_text()):
    mesh = ASSET_DIR / "meshes" / Path(source).name
    assert (mesh.with_suffix(".stl") if mesh.suffix == ".dae" else mesh).is_file(), mesh
model = mujoco.MjModel.from_xml_path(str(PSM_CLASSIC))
assert inspect_arm(model)["neq_grasp"] == 0
assert Trial(Specimen(), "elastic").m.nflex == 1
assert len(METHODS) == 9 and len(SCENARIOS) == 8
assert {"bc_cbf_recovery", "simple_backoff_stop"} <= set(METHODS)
for method in METHODS:
    assert (controller_factory(method) is None) == (method == "unconstrained_bc")
for mode, vertices in (("fast", 70), ("hires", 126)):
    env = DVRKTissueEnv(mode)
    assert env.model.nflexvert == vertices
    assert env.model.nmesh == model.nmesh > 0
    counts = equality_counts(env.model)
    assert counts["neq_grasp"] == counts["welds"] == 0
    fault = dict(generate_scenarios(1, tissue_mode=mode))["vessel_in_margin"]
    obs = env.reset(fault)
    est = estimator_factory(seed=fault.seed)
    assert est(obs).timestamp == 0.
    assert isinstance(est.__self__.last_nominal_tension_N, float)
    assert env.step().timestamp > 0.
    env.close()
"""
    subprocess.run([sys.executable, "-I", "-c", smoke, str(target)],
                   cwd=tmp_path, check=True)
