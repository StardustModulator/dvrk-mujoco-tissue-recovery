"""The paper plate can be regenerated from published statistics alone."""
import json
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image

from dvrk_tissue_recovery.bench.figures import (
    METHODS, _error_caption, _interval, _perception, _summary,
)


REPORT = Path(__file__).resolve().parents[1] / "results" / "benchmark_results_test.json"


def test_summary_uses_reported_denominators_and_channels():
    report = json.loads(REPORT.read_text())
    rows = _summary(report)
    errors, paired = _perception(report, rows)
    for mesh in rows:
        section = report[mesh]
        for metrics in rows[mesh].values():
            for key in ("escalation_tpr_pct", "escalation_fpr_pct"):
                interval = metrics[key]
                if interval["n"]:
                    assert _interval(interval)[0] == interval["estimate"]
                else:
                    assert _interval(interval) is None
        if paired:
            channels = section["perception_ablations"]["channels"]
            for label, key in (("Motor only", "motor_only"), ("RGB only", "rgb_only"),
                               ("Sensorless fusion", "fused_sensorless"), ("DV5 oracle", "oracle_dv5")):
                assert errors[mesh][label] == channels[key]["force_rmse_N"]
        else:
            assert errors[mesh].keys() == {"Raw effort", "Sensorless", "DV5 oracle"}


def test_frozen_v4_report_loads_under_renamed_method():
    report = json.loads(REPORT.read_text())
    assert "strip_rules_only" in report["methods"]  # the published file keeps its key
    rows = _summary(report)
    for mesh in rows:
        original = {row["method"]: row["metrics"] for row in report[mesh]["summary"]}
        assert "strip_rules_only" not in rows[mesh] and len(rows[mesh]) == len(original)
        assert rows[mesh]["qp_supervisor_direct"] == original["strip_rules_only"]
        assert set(rows[mesh]) <= set(METHODS)


def test_error_caption_states_rgb_only_task_outcome():
    caption = _error_caption(json.loads(REPORT.read_text()), True, "95%")
    assert "RGB only" in caption and "0/8 completions" in caption
    assert "0.080 N peak traction" in caption


def test_standalone_summary_imports_no_simulator(tmp_path):
    output = tmp_path / "figure.png"
    code = """
import sys
from dvrk_tissue_recovery.bench.figures import main
main()
assert "mujoco" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code, "--input", str(REPORT), "--output", str(output)],
                   check=True, cwd=tmp_path,
                   env={**os.environ, "PYTHONPATH": str(REPORT.parents[1] / "src")})
    with Image.open(output) as figure:
        assert figure.size == (1800, 1160)
        figure.verify()
