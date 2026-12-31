"""Run a balanced paired MuJoCo sweep and save all episode data and intervals."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import partial
import json
from multiprocessing import get_context
from os import cpu_count
from pathlib import Path
import platform
import subprocess
import sys

import mujoco
import numpy as np
import scipy

from ..contracts import EpisodeMetrics
from ..control.recovery import MAX_RETRIES
from ..sim.scene import build
from .gate0 import physics_summary
from .harness import (
    BC_METHODS, METHODS, RECOVERABLE, SCENARIOS, SEED_BASE, SEEDS_PER_MESH, SPLIT_SEEDS, UNRECOVERABLE,
    generate_scenarios, run_case,
)
from .integration import (
    CONTROL_HZ, DURATION_S, TissueEnvironment, controller_factory, estimator_factory,
)
from .policy import ActionChunkedBC, scripted_demos
from .release import measure_release
from .stats import benchmark_table, paired_tests

SENSORLESS, ORACLE = METHODS[-2:]
COMPARISONS = [(SENSORLESS, baseline) for baseline in METHODS if baseline != SENSORLESS]
SINGLE_CHANNELS = ("motor_only", "rgb_only")
ABLATION_SEEDS = {"fast": 16, "hires": 8}
DEFAULT_WORKERS = min(8, cpu_count() or 1)
COUNTERS = ("qp_solves", "qp_failures", "nan_count")


def paired_cases(n, seed, *, tissue_mode="fast"):
    """One scenario per independent seed, cycling through the strata."""
    for i, case in enumerate(generate_scenarios(n, seed, tissue_mode=tissue_mode)):
        block, scenario = divmod(i, len(SCENARIOS))
        if scenario == block % len(SCENARIOS):
            yield case


def _configuration(arm):
    if arm in SINGLE_CHANNELS:
        return SENSORLESS, arm
    return arm, "oracle_dv5" if arm == ORACLE else "fused_sensorless"


def _episode(job, policy, duration_s, *, sensorless_mode="fused_sensorless"):
    mesh, scenario, fault, arm = job
    method, channel = _configuration(arm)
    if arm in SINGLE_CHANNELS:
        sensorless_mode = channel
    factory = partial(TissueEnvironment, duration_s=duration_s, tissue_mode=mesh)
    return run_case(method, scenario, fault, policy, factory, estimator_factory,
                    controller_factory, sensorless_mode=sensorless_mode)


def _matches(e, scenario, fault, arm, *, require_channel=False):
    method, channel = _configuration(arm)
    # run_episode accepts arbitrary estimator callbacks. Only run_case knows
    # their channel, which must be explicit for all four ablation arms.
    observed = e.extra.get("perception_mode")
    return ((e.scenario, e.seed, e.method, e.extra["requires_stop"]) ==
            (scenario, fault.seed, method, fault.requires_stop)
            # These sweeps run the v4 barrier only, never a registered or true pose,
            # and the fixed regrasp with the shared budget.
            and e.extra.get("registration_mode", "v4_fixed") == "v4_fixed"
            and not e.extra.get("recovery_selector", False)
            and e.extra.get("retry_budget", MAX_RETRIES) == MAX_RETRIES
            and (observed == channel or (observed is None and not require_channel
                                         and arm in METHODS)))


def _validate(cases, episodes, arms, *, require_channel=False):
    expected = [(scenario, fault, arm) for scenario, fault in cases for arm in arms]
    if len(episodes) != len(expected) or not all(
            _matches(e, *job, require_channel=require_channel)
            for e, job in zip(episodes, expected, strict=True)):
        raise ValueError("Incomplete or misaligned method pairs")
    for e in episodes:
        positive = e.scenario in UNRECOVERABLE
        if (positive != e.extra["requires_stop"]
                or e.true_positive_escalation != (e.rase_escalated and positive)
                or e.false_positive_escalation != (e.rase_escalated and not positive)):
            raise ValueError("Inconsistent RASE ground truth")


def _totals(records):
    records = list(records)
    return {key: sum(r[key] for r in records) for key in COUNTERS}


def summarize(cases, episodes):
    _validate(cases, episodes, METHODS)
    pooled = [replace(e, scenario="all") for e in episodes]
    return dict(
        paired_seeds=len(cases),
        faults=[dict(scenario=name, **asdict(spec)) for name, spec in cases],
        summary=benchmark_table(pooled),
        by_scenario=benchmark_table(episodes),
        paired_tests=paired_tests(episodes, COMPARISONS),
        episodes=[asdict(e) for e in episodes],
        **_totals(e.extra for e in episodes),
    )


def summarize_ablations(cases, main, additional):
    """Use the first complete rounds, reusing the matched fusion and DV5 arms."""
    seeds = [fault.seed for _, fault in cases]
    reused = [e for e in main if e.seed in seeds and e.method in (SENSORLESS, ORACLE)]
    _validate(cases, reused, (SENSORLESS, ORACLE), require_channel=True)
    _validate(cases, additional, SINGLE_CHANNELS, require_channel=True)
    pooled = [replace(e, scenario="all", method=e.extra["perception_mode"])
              for e in [*additional, *reused]]
    return dict(
        paired_seeds=len(cases), seeds=seeds,
        channels={row["method"]: row["metrics"] for row in benchmark_table(pooled)},
        reused_methods=[SENSORLESS, ORACLE],
        additional_episodes=[asdict(e) for e in additional],
        additional_totals=_totals(e.extra for e in additional),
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
            expected_mode, scenario, spec, arm = jobs[count]
            count += 1
            if ((index, mode, result.steps) != (f"{count}/{len(jobs)}", expected_mode, steps)
                    or not _matches(result, scenario, spec, arm)
                    or result.extra.get("nan_count") != 0):
                raise ValueError(f"Checkpoint mismatch on line {count}")
            results[mode].append(result)
    return count


def _git_state():
    """Snapshot the source checkout before training or writing a checkpoint."""
    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=Path(__file__).resolve().parent, text=True,
            stderr=subprocess.DEVNULL).strip()

    try:
        return git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))
    except (OSError, subprocess.CalledProcessError):
        # A wheel can run outside a repository. Never claim a clean checkout.
        return None, None


def _allocation(split, fast=None, hires=None, seed=None):
    """Reserve the middle thousand IDs of each mesh for the retired v3 split."""
    if split not in SPLIT_SEEDS:
        raise ValueError("Expected dev or test split")
    defaults = SPLIT_SEEDS[split]
    start = defaults["fast"][0]
    offset = 0 if seed is None else seed
    if offset >= SEED_BASE["fast"]:
        offset -= start
    allocation = {}
    for mesh, count in (("fast", fast), ("hires", hires)):
        base, default_count = defaults[mesh]
        n = default_count if count is None else count
        if offset < 0 or n < 1 or offset + n > SEEDS_PER_MESH // 3:
            raise ValueError(f"Seed range outside the {split} split for {mesh}")
        allocation[mesh] = (base + offset, n)
    return allocation


def run_sweep(fast=None, hires=None, seed=None, workers=DEFAULT_WORKERS, checkpoint=None, *,
              split="dev"):
    if workers < 1:
        raise ValueError("Expected positive worker count")
    allocation = _allocation(split, fast, hires, seed)
    frozen_commit_sha, git_dirty = _git_state()
    cases = {mode: list(paired_cases(n, start, tissue_mode=mode))
             for mode, (start, n) in allocation.items()}
    fast_seeds = {spec.seed for _, spec in cases["fast"]}
    hires_seeds = {spec.seed for _, spec in cases["hires"]}
    disjoint = fast_seeds.isdisjoint(hires_seeds)
    if (len(fast_seeds) != allocation["fast"][1] or len(hires_seeds) != allocation["hires"][1]
            or not disjoint):
        raise ValueError("Mesh seeds must be unique and disjoint")
    jobs = []
    for i in range(max(map(len, cases.values()))):
        for mode, pairs in cases.items():
            if i < len(pairs):
                name, spec = pairs[i]
                jobs.extend((mode, name, spec, method) for method in METHODS)
    for mode, pairs in cases.items():
        jobs.extend((mode, name, spec, channel)
                    for name, spec in pairs[:ABLATION_SEEDS[mode]] for channel in SINGLE_CHANNELS)
    policy = ActionChunkedBC().fit(scripted_demos())
    worker = partial(_episode, policy=policy, duration_s=DURATION_S)
    results = {mode: [] for mode in cases}
    if checkpoint is not None:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
    count = _restore(checkpoint, jobs, results)
    pending = jobs[count:]
    # The parent already initialized EGL during training.
    # Forking its rendering threads can leave the workers blocked on a lock.
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        completed = zip(pending, pool.map(worker, pending), strict=True)
        for i, (job, result) in enumerate(completed, count + 1):
            results[job[0]].append(result)
            if checkpoint is not None:
                with checkpoint.open("a") as log:
                    print(f"{i}/{len(jobs)} {job[0]}", json.dumps(asdict(result), allow_nan=False),
                          file=log)
            if i % len(METHODS) == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} episodes", file=sys.stderr, flush=True)

    report = dict(
        split=split, frozen_commit_sha=frozen_commit_sha, git_dirty=git_dirty,
        stress_scenarios=["vessel_out_of_margin"],
        mujoco=mujoco.__version__, python=platform.python_version(), numpy=np.__version__,
        scipy=scipy.__version__, workers=workers, first_seed=min(fast_seeds),
        first_hires_seed=min(hires_seeds), duration_s=DURATION_S,
        physics_hz=2000, control_hz=CONTROL_HZ, training_seed=0,
        methods=METHODS, bc_methods=BC_METHODS, scenarios=SCENARIOS, confidence=.95,
        recoverable=RECOVERABLE, unrecoverable=UNRECOVERABLE, disjoint_seeds=disjoint,
        allocation="Round-robin scenario per seed, disjoint mesh seed blocks",
        intervals="Wilson percentages, percentile bootstrap continuous metrics",
        bootstrap_samples=2000, bootstrap_seed=0,
        counter_scope="Mesh counts cover all main methods. Benchmark totals add unique "
                      "single-channel runs. Overall totals also include both releases and steering.",
        inference=dict(
            pairing="Same scenario and seed within mesh. Pooled estimates weight each seed equally.",
            actual_slip_recovery="Percent of physical slips followed by safe completion. Paired "
                                 "tests condition on physical slip in both arms.",
            tests="Two-sided exact McNemar for completion, slip recovery and Tier 2, Wilcoxon signed-rank "
                  "with zero differences omitted for continuous outcomes",
            correction=f"Holm-Bonferroni across {len(COMPARISONS)} comparisons per endpoint "
                       "within each mesh and separately for pooled analyses",
            alpha=.05, mean_difference="A minus B, percentage points for binary endpoints",
            timing="From scheduled fault onset to first Tier 2 latch "
                   "and first frozen release command respectively, conditional on observed "
                   "true-positive events. Misses remain in the sensitivity denominator.",
        ),
    )
    all_main = []
    for mode, pairs in cases.items():
        n_main = len(pairs) * len(METHODS)
        main, additional = results[mode][:n_main], results[mode][n_main:]
        all_main.extend(main)
        report[mode] = summarize(pairs, main)
        report[mode]["perception_ablations"] = summarize_ablations(
            pairs[:ABLATION_SEEDS[mode]], main, additional)
        report[mode]["vertices"] = build(tissue_mode=mode).nflexvert
    # Seeds are disjoint across meshes. Never count the extra channel
    # ablations as additional pairs or slip events.
    report["pooled"] = dict(
        summary=benchmark_table(replace(e, scenario="all") for e in all_main),
        by_scenario=benchmark_table(all_main),
        paired_tests=paired_tests(all_main, COMPARISONS),
    )
    report["benchmark_totals"] = dict(
        main_episodes=sum(len(pairs) * len(METHODS) for pairs in cases.values()),
        unique_episodes=len(jobs),
        **_totals(e.extra for group in results.values() for e in group))
    release = report["safe_release"] = measure_release(policy)
    gate = report["gate0_v2"] = physics_summary()
    report.update(_totals([report["benchmark_totals"], release["immediate"],
                           release["two_phase"], gate]))
    if report["qp_failures"] or report["nan_count"]:
        raise RuntimeError(f"Invalid sweep: {report['qp_failures']} QP failures, "
                           f"{report['nan_count']} NaNs")
    return report


def summary_markdown(report):
    """Compact aggregate tables for documentation. Full intervals stay in JSON."""
    def interval(metric):
        if not metric["n"]:
            return "—"
        return "{estimate:.2f} [{lower:.2f}, {upper:.2f}]".format(**metric)

    lines = []
    for mode in ("fast", "hires"):
        section = report[mode]
        mesh = f" · {section['vertices']} vertices" if "vertices" in section else ""
        lines.extend([
            f"### {mode.capitalize()}{mesh} · {section['paired_seeds']} paired seeds",
            "",
            "Completion and Tier 2 rates are percentages with 95% Wilson intervals. "
            "Stop time uses a 95% bootstrap interval.",
            "",
            "| Method | Completed | Completion | Recoverable | Tier 2 TPR | Tier 2 FPR "
            "| Safe stop (s) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for row in section["summary"]:
            method = row["method"]
            metrics = row["metrics"]
            rate = metrics["completion_pct"]
            cells = [
                f"`{method}`", f"{rate['k']}/{rate['n']}", interval(rate),
                interval(metrics["recoverable_completion_pct"]),
                interval(metrics["escalation_tpr_pct"]), interval(metrics["escalation_fpr_pct"]),
                interval(metrics["time_to_safe_stop_s"]),
            ]
            lines.append("| " + " | ".join(cells) + " |")
        lines.extend([
            "",
            "| Method | Yield | No-go | Recovered / actual slips | Stops | Peak N | FTP N·s "
            "| Raw RMSE N | Nominal RMSE N | Force RMSE N | QP ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in section["summary"]:
            m = row["metrics"]
            recovery = m["actual_slip_recovery"]
            cells = [
                f"`{row['method']}`", str(m["plastic_yield_pct"]["k"]), str(m["nogo_pct"]["k"]),
                f"{recovery['k']} / {recovery['n']}", str(m["rase_pct"]["k"]),
            ]
            for key in ("peak_traction_N", "force_time_product_Ns", "raw_effort_rmse_N",
                        "nominal_force_rmse_N", "force_rmse_N", "median_qp_ms"):
                value = m[key]["estimate"]
                cells.append("—" if value is None else f"{value:.6f}")
            lines.append("| " + " | ".join(cells) + " |")
        lines.extend(["", "| Wet slip | Physical slips / trials | Recovered / slips | Recovery % [95% CI] |",
                      "|---|---:|---:|---:|"])
        for row in section["by_scenario"]:
            if row["scenario"] == "wet_slip":
                slip = row["metrics"]["slip_pct"]
                recovery = row["metrics"]["actual_slip_recovery"]
                lines.append(f"| `{row['method']}` | {slip['k']}/{slip['n']} | "
                             f"{recovery['k']}/{recovery['n']} | {interval(recovery)} |")
        lines.append("")
    lines.append(f"Two-phase release reduced peak recoil by "
                 f"{report['safe_release']['recoil_reduction_pct']:.2f}% in one matched trial.")
    lines.append(f"All runs including release and steering used {report['qp_solves']} QP solves "
                 f"with {report['qp_failures']} failures and {report['nan_count']} NaNs.")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=tuple(SPLIT_SEEDS), default="dev")
    parser.add_argument("--fast", type=int, help="Override fast paired seed count")
    parser.add_argument("--hires", type=int, help="Override hires paired seed count")
    parser.add_argument("--seed", type=int, help="First fast seed or offset within this split")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path,
                        help="Append or resume a partial run. Use only with identical code and settings.")
    args = parser.parse_args(argv)
    if args.output is None:
        args.output = Path("results") / f"benchmark_results_{args.split}.json"
    report = run_sweep(args.fast, args.hires, args.seed, args.workers, args.checkpoint,
                       split=args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(summary_markdown(report))


if __name__ == "__main__":
    main()
