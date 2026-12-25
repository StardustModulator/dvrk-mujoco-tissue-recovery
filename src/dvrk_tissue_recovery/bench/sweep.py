"""Run a balanced paired MuJoCo sweep and save all episode data and intervals."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import partial
import json
from multiprocessing import get_context
from pathlib import Path
import platform
import sys

import mujoco
import numpy as np
import scipy

from ..contracts import EpisodeMetrics
from ..sim.scene import build
from .harness import METHODS, SCENARIOS, SEED_BASE, calibrate_rewind, generate_scenarios, run_case
from .integration import (
    CONTROL_HZ, DURATION_S, TissueEnvironment, controller_factory, estimator_factory,
)
from .policy import ActionChunkedBC, scripted_demos
from .stats import benchmark_table


def paired_cases(n, seed, *, tissue_mode="fast"):
    """One scenario per independent seed, cycling through the strata."""
    for i, case in enumerate(generate_scenarios(n, seed, tissue_mode=tissue_mode)):
        block, scenario = divmod(i, len(SCENARIOS))
        if scenario == block % len(SCENARIOS):
            yield case


def _episode(job, policy, duration_s, *, sensorless_mode="fused_sensorless"):
    mesh, scenario, fault, method = job
    factory = partial(TissueEnvironment, duration_s=duration_s, tissue_mode=mesh)
    return run_case(method, scenario, fault, policy, factory, estimator_factory,
                    controller_factory, sensorless_mode=sensorless_mode)


def summarize(cases, episodes):
    expected = [(scenario, fault.seed, method)
                for scenario, fault in cases for method in METHODS]
    if [(e.scenario, e.seed, e.method) for e in episodes] != expected:
        raise ValueError("Incomplete or misaligned method pairs")
    pooled = [replace(e, scenario="all") for e in episodes]
    return dict(
        paired_seeds=len(cases),
        faults=[dict(scenario=name, **asdict(spec)) for name, spec in cases],
        summary=benchmark_table(pooled),
        by_scenario=benchmark_table(episodes),
        episodes=[asdict(e) for e in episodes],
        qp_solves=sum(e.extra["qp_solves"] for e in episodes),
        qp_failures=sum(e.extra["qp_failures"] for e in episodes),
    )


def _restore(checkpoint, jobs, results):
    """Accept only a contiguous, correctly paired prefix from this run."""
    if checkpoint is None or not checkpoint.exists():
        return 0
    steps = round(DURATION_S * CONTROL_HZ)
    with checkpoint.open() as log:
        count = 0
        for line in log:
            index, mode, data = line.split(" ", 2)
            result = EpisodeMetrics(**json.loads(data))
            if count >= len(jobs):
                raise ValueError("Checkpoint exceeds requested job count")
            expected_mode, scenario, spec, method = jobs[count]
            count += 1
            if (index, mode, result.scenario, result.seed, result.method, result.steps) != (
                    f"{count}/{len(jobs)}", expected_mode, scenario, spec.seed, method, steps):
                raise ValueError(f"Checkpoint mismatch on line {count}")
            results[mode].append(result)
    return count


def run_sweep(fast=102, hires=24, seed=1000, workers=8, checkpoint=None):
    if min(fast, hires, workers) < 1:
        raise ValueError("Expected positive counts")
    offset = seed - SEED_BASE["fast"] if seed >= SEED_BASE["fast"] else seed
    cases = {mode: list(paired_cases(n, offset, tissue_mode=mode))
             for mode, n in (("fast", fast), ("hires", hires))}
    fast_seeds = {spec.seed for _, spec in cases["fast"]}
    hires_seeds = {spec.seed for _, spec in cases["hires"]}
    assert fast_seeds.isdisjoint(hires_seeds)
    jobs = []
    for i in range(max(fast, hires)):
        for mode, pairs in cases.items():
            if i < len(pairs):
                name, spec = pairs[i]
                jobs.extend((mode, name, spec, method) for method in METHODS)
    policy = ActionChunkedBC().fit(scripted_demos())
    policy.rewind_threshold = calibrate_rewind(policy)
    worker = partial(_episode, policy=policy, duration_s=DURATION_S)
    results = {mode: [] for mode in cases}
    count = _restore(checkpoint, jobs, results)
    pending = jobs[count:]
    # The parent already initialized EGL during training and calibration.
    # Forking its rendering threads can leave the workers blocked on a lock.
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        completed = zip(pending, pool.map(worker, pending), strict=True)
        for i, (job, result) in enumerate(completed, count + 1):
            results[job[0]].append(result)
            if checkpoint is not None:
                with checkpoint.open("a") as log:
                    print(f"{i}/{len(jobs)} {job[0]}", json.dumps(asdict(result), allow_nan=False),
                          file=log)
            if i % len(METHODS) == 0:
                print(f"{i}/{len(jobs)} episodes", file=sys.stderr, flush=True)

    report = dict(
        mujoco=mujoco.__version__, python=platform.python_version(), numpy=np.__version__,
        scipy=scipy.__version__, workers=workers, first_seed=min(fast_seeds),
        first_hires_seed=min(hires_seeds), duration_s=DURATION_S,
        physics_hz=2000, control_hz=CONTROL_HZ, training_seed=0,
        methods=METHODS, scenarios=SCENARIOS, confidence=.95,
        allocation="Round-robin scenario per seed, disjoint mesh seed blocks",
        intervals="Clopper-Pearson percentages, percentile bootstrap continuous metrics",
        bootstrap_samples=2000, bootstrap_seed=0,
    )
    for mode in cases:
        report[mode] = summarize(cases[mode], results[mode])
        report[mode]["vertices"] = build(tissue_mode=mode).nflexvert
    return report


def summary_markdown(report):
    """Compact aggregate tables for documentation. Full intervals stay in JSON."""
    lines = []
    for mode in ("fast", "hires"):
        section = report[mode]
        mesh = f" · {section['vertices']} vertices" if "vertices" in section else ""
        lines.extend([
            f"### {mode.capitalize()}{mesh} · {section['paired_seeds']} paired seeds",
            "",
            "| Method | Completed | Completion % [95% CI] | Yield | No-go | Recovered / slips "
            "| Stops | Peak N | FTP N·s | Raw RMSE N | Force RMSE N | QP ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in section["summary"]:
            method = row["method"]
            metrics = row["metrics"]
            episodes = [e for e in section["episodes"] if e["method"] == method]

            def count(key):
                return sum(e[key] for e in episodes)

            rate = metrics["completion_pct"]
            cells = [
                f"`{method}`", str(count("completed")),
                "{estimate:.2f} [{low:.2f}, {high:.2f}]".format(**rate),
                str(count("plastic_yield_violated")), str(count("nogo_violated")),
                f"{count('recovered')} / {count('slip_occurred')}", str(count("rase_escalated")),
            ]
            for key in ("peak_traction_N", "force_time_product_Ns", "raw_effort_rmse_N",
                        "force_rmse_N", "median_qp_ms"):
                value = metrics[key]["estimate"]
                cells.append("—" if value is None else f"{value:.6f}")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", type=int, default=102)
    parser.add_argument("--hires", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("benchmark_results.json"))
    parser.add_argument("--checkpoint", type=Path,
                        help="Append or resume a partial run. Use only with identical code and settings.")
    args = parser.parse_args(argv)
    report = run_sweep(args.fast, args.hires, args.seed, args.workers, args.checkpoint)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(summary_markdown(report))


if __name__ == "__main__":
    main()
