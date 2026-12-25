"""One seed per mesh across all scenarios, methods and traction ablations."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .harness import METHODS, RECOVERABLE, UNRECOVERABLE, calibrate_rewind, generate_scenarios
from .integration import DURATION_S
from .policy import ActionChunkedBC, scripted_demos
from .sweep import _episode


def _trial(job, policy):
    mesh, scenario, fault, method, mode = job
    result = _episode((mesh, scenario, fault, method), policy, DURATION_S, sensorless_mode=mode)
    return dict(mesh=mesh, **asdict(result))


def run_diagnostic(seed=0, workers=6):
    """Use one frozen BC and calibrate Rewind once on independent trials.

    The two full methods already exercise fusion and DV5. Run the two
    single-channel estimators with the same recovery controller as well.
    """
    policy = ActionChunkedBC().fit(scripted_demos())
    policy.rewind_threshold = calibrate_rewind(policy)
    configurations = [(method, "fused_sensorless") for method in METHODS]
    configurations.extend(("sensorless_cbf_recovery", mode) for mode in ("motor_only", "rgb_only"))
    jobs = [(mesh, scenario, fault, method, mode)
            for mesh in ("fast", "hires")
            for scenario, fault in generate_scenarios(1, seed, tissue_mode=mesh)
            for method, mode in configurations]
    # The parent already initialized EGL during training and calibration.
    # Forking its rendering threads can leave the workers blocked on a lock.
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        return list(pool.map(partial(_trial, policy=policy), jobs))


def summarize(rows):
    """Counts over executed control ticks exclude the supervisor's policy probes."""
    groups = {}
    for row in rows:
        key = row["mesh"], row["method"], row["extra"]["perception_mode"]
        groups.setdefault(key, []).append(row)
    print("Mesh   Method                      Estimator         Done  TP  FP  Force  NoGo  "
          "QP fails  RMSE (N)  Mean ΔF (N)")
    for (mesh, method, mode), group in groups.items():
        assert {r["scenario"] for r in group} == set(RECOVERABLE + UNRECOVERABLE)
        done = sum(r["completed"] for r in group)
        tp = sum(r["true_positive_escalation"] for r in group)
        fp = sum(r["false_positive_escalation"] for r in group)
        force, nogo, fails = (sum(r["extra"][key] for r in group)
                              for key in ("force_barrier_active", "nogo_barrier_active", "qp_failures"))
        rmse = np.mean([r["force_rmse_N"] for r in group])
        width = np.mean([r["extra"]["mean_force_uncertainty_N"] for r in group])
        print(f"{mesh:6} {method:27} {mode:16} {done}/{len(RECOVERABLE)}  "
              f"{tp}/{len(UNRECOVERABLE)} {fp}/{len(RECOVERABLE)} {force:6} {nogo:5} "
              f"{fails:9} {rmse:9.3f} {width:12.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="Offset within both mesh seed blocks")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=Path("diagnostic.json"))
    args = parser.parse_args()
    rows = run_diagnostic(args.seed, args.workers)
    args.output.write_text(json.dumps(rows, allow_nan=False, indent=2) + "\n")
    summarize(rows)


if __name__ == "__main__":
    main()
