"""Enforce the simulator/CRTK boundary even for indirect observation helpers."""
import ast
from pathlib import Path

import numpy as np

from dvrk_tissue_recovery.perception import SensorlessMultimodalEstimator
from dvrk_tissue_recovery.sim import DVRKTissueEnv


ROOT = Path(__file__).resolve().parents[1] / "src" / "dvrk_tissue_recovery"
FORBIDDEN = {"flexvert_xpos", "cfrc_ext", "efc_force", "plastic"}


def _references(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            yield node.lineno, node.attr
        elif isinstance(node, ast.Name):
            yield node.lineno, node.id
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Also catch getattr(data, "field") and mapping access.
            yield node.lineno, node.value
        elif isinstance(node, ast.alias):
            yield node.lineno, node.name


def test_no_privileged_fields_or_evaluator_shortcuts():
    paths = []
    for module in ("perception", "control"):
        sources = sorted((ROOT / module).rglob("*.py"))
        assert sources
        paths.extend(sources)
    runner = ROOT / "sim" / "runner.py"
    for path in [*paths, runner]:
        tree = ast.parse(path.read_text(), filename=str(path))
        # Cover all runner helpers as well as _observe itself. Even the oracle
        # consumes an explicit instrument reading, never a simulator array.
        for line, name in _references(tree):
            assert name not in FORBIDDEN, (path, line, name)
        if path == runner:
            functions = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
            for method in ("_observe", "_vision"):
                names = {name for _, name in _references(functions[method])}
                assert names.isdisjoint({"evaluator", "edge_position", "rest_edge",
                                         "traction_N", "oracle_tension_N"})
        else:
            names = {name for _, name in _references(tree)}
            assert names.isdisjoint({"evaluator", "GroundTruthEvaluator", "mj_contactForce"})


def test_sensorless_rgb_and_effort_work_with_evaluator_disabled(monkeypatch):
    class ForbiddenEvaluator:
        def __getattr__(self, name):
            raise AssertionError(f"Access to evaluator.{name} during observation")

    env = DVRKTissueEnv()
    try:
        estimator = SensorlessMultimodalEstimator()
        monkeypatch.setattr(env, "evaluator", ForbiddenEvaluator())
        renderer = env._sensor_renderer
        # Replay fixed pixels while poisoning the material-point buffer. Do
        # not ask the rasterizer to draw non-finite geometry.
        rgb = env.camera_rgb.copy()
        monkeypatch.setattr(renderer, "update_scene", lambda *args, **kwargs: None)
        monkeypatch.setattr(renderer, "render", lambda: rgb)
        env.data.flexvert_xpos[:] = np.nan
        env.data.time = .04
        obs = env._publish_observation()
        assert obs.oracle_tension_N is None
        assert not obs.visual_edge.occluded
        assert np.isfinite(obs.visual_edge.edge_pos_m).all()
        assert np.isfinite(estimator(obs).tension_hat_N)

        # A downward image shift changes the edge with stationary joints.
        rgb[:] = np.roll(rgb, 6, axis=0)
        env.data.time = .07
        moved = env._publish_observation()
        assert .002 < moved.visual_edge.stretch_m < .004
        assert moved.visual_edge.edge_vel_mps[2] < 0.
        estimator(moved)

        # No fault flag. Changing only the pixels must cause blindness.
        rgb.fill(0)
        env.data.time = .10
        obs = env._publish_observation()
        assert obs.visual_edge.occluded and obs.visual_edge.confidence == 0.
        estimate = estimator(obs)
        assert estimate.motor_weight == 1. and estimate.rgb_weight == 0.
        assert np.isfinite(estimate.tension_hat_N)
    finally:
        env.close()
