"""The paper plate can be regenerated from published statistics alone."""
import json
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image

from dvrk_tissue_recovery.bench.figures import _interval, _perception, _summary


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
