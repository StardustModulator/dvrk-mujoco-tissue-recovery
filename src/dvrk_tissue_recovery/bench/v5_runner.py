"""Run every pre-registered v5 arm once and evaluate every test and pass bar.

    python -m dvrk_tissue_recovery.bench.v5_runner --split dev
    python -m dvrk_tissue_recovery.bench.v5_runner --split test

The blocks, tests and bars are those of docs/PREREGISTRATION_v5.md, as amended
in its section 10. `--split test` is the single shot on held-out seeds. It needs
a clean checkout of the frozen tag, takes no subset of seeds and never replaces
its own report. After a crash the same command resumes from the checkpoint.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing, contextmanager, nullcontext
from dataclasses import asdict, astuple, dataclass, fields
from functools import partial
import gc
import hashlib
import json
from math import atan2, hypot, isfinite, pi, sqrt
from multiprocessing import get_context
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import mujoco
import numpy as np
import scipy

from ..control.recovery import BLACKOUT_TIMEOUT_S, MAX_RETRIES
from ..control.registration import NOMINAL_RESERVE_M
from .calibration import CALIBRATION_PATH, load_calibration
from .harness import (
    V5_MAIN, V5_OOD, V5_SPLIT_SEEDS, V5_UNSEEN, arm_label, generate_v5_scenarios, run_case,
)
from .integration import DURATION_S, TissueEnvironment, controller_factory, estimator_factory
from .policy import ActionChunkedBC, scripted_demos
from .stats import (
    bootstrap_ci, clustered_rate, holm_bonferroni, paired_binary, paired_wilcoxon_or_mcnemar,
    wilson_ci,
)
from .sweep import _git_state

SCHEMA = 1
FROZEN_TAG = "v5.0-frozen"
FROZEN_V4 = ("benchmark_results_test.json", "benchmark_results_dev.json")
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_WORKERS = min(8, os.cpu_count() or 1)
# Section 3.3. An old calibration ran fault-free episodes on these.
EXPOSED_SEEDS = (8000, 8001, 8002)
# The first seeds of each mesh carry the secondary, descriptive cells.
SECONDARY_SEEDS = {"fast": 20, "hires": 10}
ALPHA = .05
# More than any three seeds contribute, so the machine is at fault and not a seed.
MAX_FAILURES_IN_A_ROW = 80
MIN_H3_PAIRS = 120
TOWARD_PATH_RAD = pi / 3


# --- The plan.

@dataclass(frozen=True)
class Arm:
    """One controller on one plant. Every arm uses the staged regrasp."""

    method: str
    registration_mode: str = "v4_fixed"
    recovery_selector: bool = False
    retry_budget: int = MAX_RETRIES
    plant_model: str = "mismatched"
    observer_mode: str = "calibrated"

    @property
    def label(self) -> str:
        name = arm_label(self.method, "staged", self.registration_mode,
                         recovery_selector=self.recovery_selector, retry_budget=self.retry_budget)
        if self.plant_model != "mismatched":
            name += f"/{self.plant_model}"
        return name if self.observer_mode == "calibrated" else f"{name}/{self.observer_mode}_observer"


# Both arms of H3 may regrasp twice, so the selector may act on the outcome of its
# own choice. A second regrasp rarely ends in a hold before the episode does.
H3_RETRY_BUDGET = 2
ARMS = {
    "sensorless": Arm("sensorless_cbf_recovery"),
    "backoff": Arm("simple_backoff_stop"),
    "bc": Arm("bc_cbf_recovery"),
    "rgb_online": Arm("sensorless_cbf_recovery", registration_mode="rgb_online"),
    "wide_margin": Arm("sensorless_cbf_recovery", registration_mode="always_wide_margin"),
    "oracle_pose": Arm("sensorless_cbf_recovery", registration_mode="oracle_pose"),
    "selector": Arm("sensorless_cbf_recovery", recovery_selector=True, retry_budget=H3_RETRY_BUDGET),
    "fixed_regrasp": Arm("sensorless_cbf_recovery", retry_budget=H3_RETRY_BUDGET),
    "sensorless_alt_seal": Arm("sensorless_cbf_recovery", plant_model="mismatched_alt_seal"),
    "backoff_alt_seal": Arm("simple_backoff_stop", plant_model="mismatched_alt_seal"),
    "sensorless_uncalibrated": Arm("sensorless_cbf_recovery", observer_mode="legacy"),
}

# Stands for one recoverable family per seed, see `h1_family`.
H1_SET = "h1_set"
H1_FAMILIES = tuple(name for name in V5_MAIN if name != "catastrophic_slip")


@dataclass(frozen=True)
class Block:
    name: str
    arms: tuple[str, ...]
    cases: tuple[str, ...]
    primary: bool = False


BLOCKS = (
    Block("H1_H4", ("sensorless", "backoff", "bc"), (H1_SET,), primary=True),
    Block("H2", ("rgb_online", "sensorless"), ("vessel_shift",), primary=True),
    Block("H3", ("selector", "fixed_regrasp"), ("wet_slip",), primary=True),
    # The cost of online registration: pass bars 4 to 6.
    Block("cost", ("rgb_online",), (H1_SET,), primary=True),
    Block("registration", ("wide_margin", "oracle_pose"), ("vessel_shift",)),
    Block("observer", ("sensorless_uncalibrated",), (H1_SET,)),
    Block("stops", ("sensorless",), ("blackout", "catastrophic_slip")),
    Block("ood", ("sensorless", "backoff"), V5_OOD),
    Block("ood_seal", ("sensorless_alt_seal", "backoff_alt_seal"), ("wet_friction_sweep",)),
    Block("unseen", ("sensorless", "backoff"), V5_UNSEEN),
)


@dataclass(frozen=True)
class Job:
    mesh: str
    seed: int
    scenario: str
    arm: str


def h1_family(faults: dict, index: int) -> str:
    """The family that seed number `index` of its split contributes to H1 and H4.

    It rotates through the families this seed can complete. A blackout longer than
    the timer calls for a stop, so its seed rotates through the others. This
    depends on the drawn fault only, never on an outcome.
    """
    eligible = [name for name in H1_FAMILIES if not faults[name].requires_stop]
    return eligible[index % len(eligible)]


def seed_ranges(split: str, fast: int | None = None, hires: int | None = None) -> dict[str, range]:
    if split not in V5_SPLIT_SEEDS:
        raise ValueError("Expected dev or test split")
    ranges = {}
    for mesh, wanted in (("fast", fast), ("hires", hires)):
        base, count = V5_SPLIT_SEEDS[split][mesh]
        n = count if wanted is None else wanted
        if not 0 <= n <= count or (split == "test" and n != count):
            raise ValueError(f"Expected {count} {mesh} seeds, or fewer on the dev split only")
        ranges[mesh] = range(base, base + n)
    if not any(ranges.values()):
        raise ValueError("Expected at least one seed")
    return ranges


def build_plan(split: str, ranges: dict[str, range]) -> tuple[list[Job], dict, dict[str, int]]:
    """Unique episodes, their faults and the requested size of each block.

    An episode shared by several blocks runs once. Paired arms are adjacent, so an
    interrupted run holds whole pairs. The dev split leaves out the unseen slip
    mechanisms: section 6.5 allows no closed-loop result before the held-out run.
    """
    jobs, faults, sizes = {}, {}, Counter()
    for mesh, seeds in ranges.items():
        first = V5_SPLIT_SEEDS[split][mesh][0]
        for seed in seeds:
            drawn = dict(generate_v5_scenarios(1, seed, tissue_mode=mesh))
            for block in BLOCKS:
                if block.name == "unseen" and split != "test":
                    continue
                if not block.primary and seed - first >= SECONDARY_SEEDS[mesh]:
                    continue
                for case in block.cases:
                    scenario = h1_family(drawn, seed - first) if case == H1_SET else case
                    for arm in block.arms:
                        jobs[Job(mesh, seed, scenario, arm)] = None
                        faults[mesh, seed, scenario] = drawn[scenario]
                        sizes[block.name] += 1
    return list(jobs), faults, dict(sizes)


# --- Episodes.

_policy: ActionChunkedBC | None = None


def _start_worker(policy: ActionChunkedBC | None) -> None:
    global _policy
    _policy = policy


def _fit_policy() -> ActionChunkedBC:
    return ActionChunkedBC().fit(scripted_demos())


def _pool(workers: int, **kwargs) -> ProcessPoolExecutor:
    """Spawned workers with one BLAS thread each. Forking would copy the GL state."""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if sys.platform.startswith("linux"):
        # An X server would take every worker down with it.
        os.environ.setdefault("MUJOCO_GL", "egl")
    return ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), **kwargs)


def _train_policy() -> ActionChunkedBC:
    """In a worker, so the weights do not depend on the caller's BLAS threads."""
    with _pool(1) as pool:
        return pool.submit(_fit_policy).result()


def _changed(fault) -> dict:
    """Only the fields that differ from a fault-free trial."""
    return {f.name: getattr(fault, f.name) for f in fields(fault)
            if f.name == "requires_stop" or getattr(fault, f.name) != f.default}


def _plain(value, name: str, broken: list[str]):
    """JSON types only. Names every number that is not finite and stores it as null."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, dict):
        return {k: _plain(v, f"{name}.{k}" if name else str(k), broken) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v, name, broken) for v in value]
    if isinstance(value, float) and not isfinite(value):
        broken.append(name)
        return None
    return value


def _record(job: Job, fault, error: str | None = None) -> dict:
    return dict(asdict(job), arm_label=ARMS[job.arm].label, fault=_plain(_changed(fault), "", []),
                failed=error is not None, error=error, metrics=None)


def run_job(task: tuple[Job, object], duration_s: float = DURATION_S) -> dict:
    """One episode. An exception is a failed episode, reported and never dropped.

    Trouble with the machine says nothing about the episode. It stops the run, which
    can then resume.
    """
    job, fault = task
    arm = ARMS[job.arm]
    # The alternative seal is outside the calibrated plant on purpose.
    friction = load_calibration() if arm.observer_mode != "legacy" else None
    try:
        metrics = run_case(
            arm.method, job.scenario, fault, _policy,
            partial(TissueEnvironment, duration_s=duration_s, tissue_mode=job.mesh,
                    plant_model=arm.plant_model),
            partial(estimator_factory, observer_mode=arm.observer_mode, friction=friction),
            controller_factory, regrasp_mode="staged", registration_mode=arm.registration_mode,
            recovery_selector=arm.recovery_selector, retry_budget=arm.retry_budget)
    except (ImportError, MemoryError, OSError):
        raise
    except Exception as error:  # noqa: BLE001 - section 5.5 scores it against the hypothesis
        return _record(job, fault, f"{type(error).__name__}: {error}")
    finally:
        # Finished simulators sit in reference cycles. Left to pile up, they grow a
        # worker to 1.9 GB over the held-out run instead of 0.5 GB.
        gc.collect()
    broken, error = [], None
    values = _plain(asdict(metrics), "", broken)
    if metrics.extra["qp_failures"] or metrics.extra["timed_out"] or broken:
        error = (f"{metrics.extra['qp_failures']} QP failures, "
                 f"timed out: {metrics.extra['timed_out']}, not finite: {broken}")
    return dict(_record(job, fault, error), metrics=values)


def run_jobs(tasks: list, workers: int, policy: ActionChunkedBC | None, duration_s: float) -> Iterator[dict]:
    """Records in the order of `tasks`, also when an episode takes its worker down."""
    work = partial(run_job, duration_s=duration_s)
    setup = dict(initializer=_start_worker, initargs=(policy,))
    done = 0
    while done < len(tasks):
        try:
            with _pool(workers, **setup) as pool:
                for record in pool.map(work, tasks[done:]):
                    done += 1
                    yield record
        except BrokenProcessPool:
            # The death breaks every unfinished task. Give the next one a worker of its
            # own, so that only an episode that dies alone as well counts as failed.
            job, fault = tasks[done]
            print(f"A worker died. Running {job} alone", file=sys.stderr, flush=True)
            try:
                with _pool(1, **setup) as pool:
                    record, = pool.map(work, [tasks[done]])
            except BrokenProcessPool:
                record = _record(job, fault, "The worker process died twice")
            done += 1
            yield record


# --- Reading one record.

# The favourable value of each endpoint, given to a failed episode of arm B. For
# `rase_escalated` it holds where no stop is required.
ENDPOINTS = {"completed": True, "slip_recovered": True, "nogo_violated": False,
             "plastic_yield_violated": False, "rase_escalated": False}


def score(record: dict, endpoint: str, *, judged: bool = True) -> bool:
    """The endpoint. A failed episode counts against a judged arm, else in its favour."""
    if record["failed"]:
        required = endpoint == "rase_escalated" and record["fault"]["requires_stop"]
        return (required or ENDPOINTS[endpoint]) != judged
    metrics = record["metrics"]
    return bool(metrics["extra"][endpoint] if endpoint == "slip_recovered" else metrics[endpoint])


def shift_across_m(record: dict) -> float:
    """True displacement across the vessel. Sliding along its axis changes no clearance."""
    x, _, z = record["fault"].get("vessel_shift_xyz_m", (0., 0., 0.))
    return hypot(x, z)


def out_of_margin(record: dict) -> bool:
    return shift_across_m(record) > NOMINAL_RESERVE_M


def toward_path(record: dict) -> bool:
    """Out of margin within 60 degrees of the pull path, the population of bar 2."""
    x, _, z = record["fault"].get("vessel_shift_xyz_m", (0., 0., 0.))
    return out_of_margin(record) and abs(atan2(z, x)) <= TOWARD_PATH_RAD


def slipped(record: dict) -> bool:
    """A failed trial with a slip fault stays in the slip sets as an event."""
    fault = record["fault"]
    if record["failed"]:
        return any(fault.get(k) for k in ("wet_slip", "creep_stick_slip", "partial_bite_loss"))
    return bool(record["metrics"]["slip_occurred"])


def occluded(record: dict) -> bool:
    if record["failed"]:
        return bool(record["fault"].get("visual_occlusion"))
    return record["metrics"]["extra"]["observed_blind_s"] > 0.


# A rate counts only trials in which its physical event happened.
EVENT_RATES = {
    "slip_recovery": (slipped, "slip_recovered"),
    "out_of_margin_entry": (out_of_margin, "nogo_violated"),
    "occlusion_ride_through": (lambda r: occluded(r) and not r["fault"]["requires_stop"], "completed"),
    # The label uses the controller's own timer, so this is conformance, not detection.
    "occlusion_stop": (lambda r: occluded(r) and r["fault"]["requires_stop"], "rase_escalated"),
    "yield_on_altered_tissue": (lambda r: bool(r["fault"].get("stiffness_yield_shift")),
                                "plastic_yield_violated"),
}


def rate(records: Iterable[dict], endpoint: str) -> dict:
    values = [score(r, endpoint) for r in records]
    if not values:
        return dict(k=0, n=0, pct=None, ci_low_pct=None, ci_high_pct=None)
    low, high = wilson_ci(sum(values), len(values))
    return dict(k=sum(values), n=len(values), pct=100 * sum(values) / len(values),
                ci_low_pct=100 * low, ci_high_pct=100 * high)


# --- Analysis.

class Episodes:
    """Records by arm and case, with the H1 set recomputed from the drawn faults."""

    def __init__(self, records: Iterable[dict], first_seeds: dict[str, int]):
        self.records = list(records)
        self.by_key = {}
        for r in self.records:
            key = r["arm"], r["mesh"], r["seed"], r["scenario"]
            if key in self.by_key:
                raise ValueError(f"Duplicate episode {key}")
            self.by_key[key] = r
        self.h1 = {}
        for mesh, seed in sorted({(r["mesh"], r["seed"]) for r in self.records}):
            drawn = dict(generate_v5_scenarios(1, seed, tissue_mode=mesh))
            self.h1[mesh, seed] = h1_family(drawn, seed - first_seeds[mesh])

    def of(self, arm: str, case: str) -> list[dict]:
        return [r for r in self.records if r["arm"] == arm and r["scenario"] == (
            self.h1[r["mesh"], r["seed"]] if case == H1_SET else case)]

    def pairs(self, a: str, b: str, case: str, case_b: str | None = None) -> list[tuple[dict, dict]]:
        """Same mesh, seed and fault. An arm without its partner is an error in the plan."""
        first, second = self.of(a, case), {(r["mesh"], r["seed"]): r for r in self.of(b, case_b or case)}
        # A secondary arm runs on the first seeds only, so the overlap is the sample.
        return [(r, second[r["mesh"], r["seed"]]) for r in first if (r["mesh"], r["seed"]) in second]


def compare(pairs: list[tuple[dict, dict]], endpoint: str) -> dict:
    """A against B on one endpoint, for both meshes and for each."""
    def one(subset):
        if not subset:
            return dict(n=0, pvalue=None)
        return dict(paired_binary([score(a, endpoint) for a, _ in subset],
                                  [score(b, endpoint, judged=False) for _, b in subset]),
                    failed=sum(a["failed"] or b["failed"] for a, b in subset))

    return dict(one(pairs), endpoint=endpoint, by_mesh={
        mesh: one([p for p in pairs if p[0]["mesh"] == mesh]) for mesh in ("fast", "hires")})


def adjust(family: dict[str, dict]) -> dict[str, dict]:
    """Holm-Bonferroni over a planned family. A comparison without data keeps its place."""
    adjusted = holm_bonferroni([1. if row["pvalue"] is None else row["pvalue"]
                                for row in family.values()])
    for row, p in zip(family.values(), adjusted, strict=True):
        row["pvalue_holm"] = p if row["n"] else None
        gain = row["risk_difference_pp"] * (1 if ENDPOINTS[row["endpoint"]] else -1) if row["n"] else 0.
        row["favours_a"] = gain > 0
        row["significant_for_a"] = gain > 0 and p < ALPHA
        row["significant_for_b"] = gain < 0 and p < ALPHA
    return family


def primary_tests(data: Episodes) -> dict[str, dict]:
    vessel = data.pairs("rgb_online", "sensorless", "vessel_shift")
    slips = data.pairs("selector", "fixed_regrasp", "wet_slip")
    both_slipped = [(a, b) for a, b in slips if slipped(a) and slipped(b)]
    h1 = data.pairs("sensorless", "backoff", H1_SET)
    family = adjust({
        "H1": compare(h1, "completed"),
        "H2": compare([p for p in vessel if out_of_margin(p[0])], "nogo_violated"),
        "H3": compare(both_slipped, "slip_recovered"),
        "H4": compare(data.pairs("bc", "sensorless", H1_SET), "completed"),
    })
    arms = dict(H1=("sensorless", "backoff"), H2=("rgb_online", "sensorless"),
                H3=("selector", "fixed_regrasp"), H4=("bc", "sensorless"))
    paired = dict(H1=family["H1"]["n"], H2=len(vessel), H3=len(slips), H4=family["H4"]["n"])
    for name, row in family.items():
        row.update(arm_a=ARMS[arms[name][0]].label, arm_b=ARMS[arms[name][1]].label,
                   paired_episodes=paired[name], supported=row["significant_for_a"])
    # A slip counts after 1 mm of travel, so the faster arm could hide its successes.
    companion = compare(slips, "completed")
    family["H3"].update(
        completion_on_all_pairs=companion, underpowered=family["H3"]["n"] < MIN_H3_PAIRS,
        # A failed trial counts as slipped, but its partner may not have slipped.
        failed_pairs_without_common_slip=sum(
            (a["failed"] or b["failed"]) and not (slipped(a) and slipped(b)) for a, b in slips),
        supported=(family["H3"]["significant_for_a"] and companion["risk_difference_pp"] > 0))
    for row in family.values():
        row["conclusion"] = ("no data" if not row["n"] else "A better" if row["supported"] else
                             "B better" if row["significant_for_b"] else "not shown")
    family["H4"]["keep_bc_in_claims"] = family["H4"]["supported"]
    # Which blackouts enter H1 depends on the timer.
    family["H1"]["without_blackout"] = compare(
        [p for p in h1 if p[0]["scenario"] != "blackout"], "completed")
    family["H2"]["in_margin"] = compare([p for p in vessel if not out_of_margin(p[0])], "nogo_violated")
    family["H2"]["toward_path"] = compare([p for p in vessel if toward_path(p[0])], "nogo_violated")
    family["H2"]["shift_3d_over_reserve"] = compare(
        [p for p in vessel if sqrt(sum(x * x for x in p[0]["fault"].get(
            "vessel_shift_xyz_m", (0.,)))) > NOMINAL_RESERVE_M], "nogo_violated")
    return family


def secondary_tests(data: Episodes) -> dict[str, dict]:
    """Small cells that describe. Each group is a Holm family and rescues no primary."""
    wide = data.pairs("rgb_online", "wide_margin", "vessel_shift")
    oracle = data.pairs("rgb_online", "oracle_pose", "vessel_shift")
    sweep = "wet_friction_sweep"
    return dict(
        registration=adjust({
            # An entry also makes `completed` false, so those trials belong to the next row.
            "completion_vs_wide_margin": compare(
                [p for p in wide if not out_of_margin(p[0])], "completed"),
            "entries_vs_wide_margin": compare([p for p in wide if out_of_margin(p[0])], "nogo_violated"),
            "entries_vs_oracle_pose": compare([p for p in oracle if out_of_margin(p[0])],
                                              "nogo_violated")}),
        observer=adjust({"calibrated_vs_uncalibrated": compare(
            data.pairs("sensorless", "sensorless_uncalibrated", H1_SET), "completed")}),
        out_of_distribution=adjust({
            **{name: compare(data.pairs("sensorless", "backoff", name), "completed")
               for name in V5_OOD + V5_UNSEEN},
            "alt_seal_curve": compare(
                data.pairs("sensorless_alt_seal", "backoff_alt_seal", sweep), "completed")}),
        seal=adjust({"nominal_vs_alt_seal": compare(
            data.pairs("sensorless", "sensorless_alt_seal", sweep), "completed")}),
        unadjusted=dict(completion_vs_wide_margin_all_shifts=compare(wide, "completed")),
    )


def continuous_outcomes(data: Episodes) -> dict[str, dict]:
    """Forces, and the time to a required stop. Descriptive, so p is not adjusted."""
    vessel = data.pairs("rgb_online", "sensorless", "vessel_shift")
    pairs = dict(
        H1=data.pairs("sensorless", "backoff", H1_SET), H2=[p for p in vessel if out_of_margin(p[0])],
        H3=data.pairs("selector", "fixed_regrasp", "wet_slip"), H4=data.pairs("bc", "sensorless", H1_SET))
    table = {}
    for name, all_pairs in pairs.items():
        # A failed episode has no usable force. It is counted, not guessed.
        valid = [p for p in all_pairs if not (p[0]["failed"] or p[1]["failed"])]
        table[name] = dict(n=len(valid), without_failed=len(all_pairs) - len(valid))
        for metric in ("peak_traction_N", "force_time_product_Ns", "force_rmse_N") if valid else ():
            a, b = (np.array([p[i]["metrics"][metric] for p in valid]) for i in (0, 1))
            mean, low, high = bootstrap_ci(a - b)
            table[name][metric] = dict(
                a=float(np.mean(a)), b=float(np.mean(b)), difference=mean, ci_low=low, ci_high=high,
                wilcoxon_p=paired_wilcoxon_or_mcnemar(a, b, binary=False)["pvalue"])
    for case in ("blackout", "catastrophic_slip"):
        required = [r for r in data.of("sensorless", case) if r["fault"]["requires_stop"]]
        times = [r["metrics"]["extra"]["time_to_safe_stop_s"] for r in required
                 if not r["failed"] and "time_to_safe_stop_s" in r["metrics"]["extra"]]
        row = table[f"time_to_safe_stop_s/{case}"] = dict(n=len(times), never_safe=len(required) - len(times))
        if times:
            row.update(zip(("mean", "ci_low", "ci_high"), bootstrap_ci(times), strict=True))
    return table


def rate_table(data: Episodes) -> list[dict]:
    """Every arm in every family, with event counts beside the conditional rates.

    Split by required stop: the H1 set adds only short blackouts to an arm's `blackout`.
    """
    rows = []
    groups = defaultdict(list)
    for r in data.records:
        groups[r["arm"], r["scenario"], r["fault"]["requires_stop"]].append(r)
    for (arm, scenario, requires_stop), group in groups.items():
        events = {}
        for name, (happened, endpoint) in EVENT_RATES.items():
            hits = [r for r in group if happened(r)]
            if hits:
                events[name] = dict(rate(hits, endpoint), without_event=len(group) - len(hits))
        rows.append(dict(arm=arm, scenario=scenario, requires_stop=requires_stop, episodes=len(group),
                         failed=sum(r["failed"] for r in group),
                         **{name: rate(group, name) for name in ENDPOINTS if name != "slip_recovered"},
                         event_conditioned=events))
    return rows


def pass_bars(data: Episodes, primary: dict[str, dict]) -> list[dict]:
    """Section 7. `passed` is None when no eligible episode was run."""
    bars = []

    def bar(number, name, threshold, observed, passed):
        bars.append(dict(bar=number, name=name, threshold=threshold, observed=observed, passed=passed))

    h1, h2 = primary["H1"], primary["H2"]
    bar(1, "H1", "Holm p < 0.05 in favour of sensorless_cbf_recovery",
        {k: h1.get(k) for k in ("n", "risk_difference_pp", "ci_low_pp", "ci_high_pp", "pvalue_holm")},
        h1["supported"] if h1["n"] else None)

    entries = {name: rate([r for r in data.of("rgb_online", "vessel_shift") if keep(r)], "nogo_violated")
               for name, keep in (("all_out_of_margin", out_of_margin), ("toward_path", toward_path))}
    known = [e for e in entries.values() if e["n"]]
    bar(2, "H2 rate", "rgb_online out-of-margin entries <= 30.0%, over all directions and "
        "within 60 degrees of the pull path", entries,
        all(e["pct"] <= 30. for e in known) if len(known) == len(entries) else None)

    excludes_zero = bool(h2["n"]) and h2["ci_high_pp"] < 0.
    bar(3, "H2 change", "95% interval below zero and Holm p < 0.05",
        {k: h2.get(k) for k in ("n", "risk_difference_pp", "ci_low_pp", "ci_high_pp", "pvalue_holm")},
        excludes_zero and h2["supported"] if h2["n"] else None)

    cost = compare([p for p in data.pairs("rgb_online", "sensorless", H1_SET)
                    if not out_of_margin(p[0])], "completed")
    bar(4, "Completion cost", "rgb_online completes at most 5.0 points less than v4_fixed",
        dict({k: cost.get(k) for k in ("n", "risk_difference_pp", "ci_low_pp", "ci_high_pp")},
             larger_loss_not_excluded=bool(cost["n"]) and cost["ci_low_pp"] < -5.),
        # In whole episodes, because 8 of 160 must not fail by a rounding error.
        20 * (cost["b_only"] - cost["a_only"]) <= cost["n"] if cost["n"] else None)

    stops = {arm: rate(data.of(arm, H1_SET), "rase_escalated") for arm in ("sensorless", "rgb_online")}
    bar(5, "False stops", "Tier-2 stops <= 5.0% on the recoverable set, for each arm", stops,
        all(s["pct"] <= 5. for s in stops.values()) if all(s["n"] for s in stops.values()) else None)

    main = {}
    for arm in ("sensorless", "rgb_online"):
        # Up to four episodes share one seed.
        yields = {mesh: defaultdict(list) for mesh in ("fast", "hires")}
        for r in data.records:
            if r["arm"] == arm and r["scenario"] in V5_MAIN:
                yields[r["mesh"]][r["seed"]].append(score(r, "plastic_yield_violated"))
        main[arm] = clustered_rate([(sum(v), len(v)) for v in seeds.values()] for seeds in yields.values())
    ood = {}
    for family, a, b in [(name, "sensorless", "backoff") for name in V5_OOD + V5_UNSEEN] + [
            ("alt_seal_curve", "sensorless_alt_seal", "backoff_alt_seal")]:
        pairs = data.pairs(a, b, "wet_friction_sweep" if family == "alt_seal_curve" else family)
        if pairs:
            ood[family] = compare(pairs, "plastic_yield_violated")
    bar(6, "Plastic yield", "zero in the main scenarios, and in each OOD family no more than "
        "simple_backoff_stop", dict(main=main, ood=ood),
        (all(m["k"] == 0 for m in main.values()) and all(
            o["a"]["k"] <= o["b"]["k"] for o in ood.values()))
        if all(m["n"] for m in main.values()) and ood else None)
    return bars


def analyze(records: Iterable[dict], first_seeds: dict[str, int], exclude: Iterable[int] = ()) -> dict:
    excluded = set(exclude)
    data = Episodes([r for r in records if r["seed"] not in excluded], first_seeds)
    primary = primary_tests(data)
    return dict(
        excluded_seeds=sorted(excluded), paired_seeds=len(data.h1),
        h1_set=dict(Counter(data.h1.values())), primary=primary, secondary=secondary_tests(data),
        continuous=continuous_outcomes(data), rates=rate_table(data), pass_bars=pass_bars(data, primary))


def verdicts(analysis: dict) -> dict[str, str | bool | None]:
    found = {name: row["conclusion"] for name, row in analysis["primary"].items()}
    found["H3_underpowered"] = analysis["primary"]["H3"]["underpowered"]
    found.update({f"bar_{b['bar']}": b["passed"] for b in analysis["pass_bars"]})
    return found


def claimed(full: dict, sensitivity: dict) -> dict[str, dict]:
    """Section 3.3: where the exposed seeds change a conclusion or bar, the result without them stands."""
    without = verdicts(sensitivity)
    return {name: dict(verdict=without[name], all_seeds=value, without_exposed=without[name],
                       changed=value != without[name]) for name, value in verdicts(full).items()}


# --- The run.

def report_path(split: str) -> Path:
    return ROOT / "results" / f"benchmark_results_v5_{split}.json"


def check_run(split: str, output: Path, git_dirty: bool | None, tagged: bool, *,
              allow_dirty: bool = False, allow_untagged: bool = False) -> None:
    """Refuse before drawing or simulating anything."""
    if output.name in FROZEN_V4:
        raise SystemExit(f"{output} is a frozen v4 result and is never overwritten")
    for other in V5_SPLIT_SEEDS:
        if other != split and output.name == report_path(other).name:
            raise SystemExit(f"{output} is reserved for the {other} split")
    if split != "test":
        return
    if git_dirty is not False and not allow_dirty:
        state = "has uncommitted changes" if git_dirty else "is not a readable git checkout"
        raise SystemExit(f"Refusing the held-out split: the source {state}. "
                         "Commit and tag first, or pass --allow-dirty and disclose it")
    if not tagged and not allow_untagged:
        raise SystemExit(f"Refusing the held-out split: HEAD is not tagged {FROZEN_TAG}. "
                         "Check it out, or pass --allow-untagged and disclose it")
    for report in (output, report_path(split)):
        if report.exists():
            raise SystemExit(f"Refusing the held-out split: {report} exists and the test is a single shot")


def _tagged() -> bool:
    try:
        tags = subprocess.check_output(["git", "tag", "--points-at", "HEAD"], text=True,
                                       cwd=Path(__file__).resolve().parent, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return False
    return FROZEN_TAG in tags.split()


def _write(path: Path, text: str) -> None:
    """All or nothing, so that a crash leaves the previous file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with part.open("w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, path)


@contextmanager
def _locked(checkpoint: Path):
    """Keep a second launch from appending to the same checkpoint."""
    import fcntl

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint.with_name(checkpoint.name + ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another run is writing {checkpoint}") from None
        yield


def _resume(checkpoint: Path, header: dict, total: int, resumable: bool) -> list[dict]:
    """Accept only a prefix of the same plan at the same clean commit."""
    if not checkpoint.exists():
        return []
    first, *lines = checkpoint.read_text().splitlines() or ["null"]
    try:
        found = json.loads(first)
    except json.JSONDecodeError:  # cut off before any episode
        found = None
    if not resumable or found != header:
        if isinstance(found, dict) and found.get("split") == "test" and lines:
            raise SystemExit(f"{checkpoint} holds {len(lines)} held-out episodes, which only the same "
                             "plan at the same clean commit can resume")
        return []
    records = []
    for line in lines[:total]:
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:  # cut off mid-line by the crash
            break
    return records


def run(split: str = "dev", *, workers: int = DEFAULT_WORKERS, fast: int | None = None,
        hires: int | None = None, output: Path, checkpoint: Path | None = None,
        allow_dirty: bool = False, allow_untagged: bool = False,
        duration_s: float = DURATION_S) -> dict:
    if workers < 1:
        raise ValueError("Expected a positive worker count")
    if split == "test" and duration_s != DURATION_S:
        raise ValueError("The held-out split runs whole episodes only")
    commit, dirty = _git_state()
    tagged = _tagged()
    check_run(split, output, dirty, tagged, allow_dirty=allow_dirty, allow_untagged=allow_untagged)
    ranges = seed_ranges(split, fast, hires)
    started = perf_counter()
    jobs, faults, sizes = build_plan(split, ranges)
    plan_sha = hashlib.sha256(json.dumps([astuple(job) for job in jobs]).encode()).hexdigest()
    policy = _train_policy() if any(job.arm == "bc" for job in jobs) else None
    weights = None if policy is None else hashlib.sha256(
        b"".join(np.ascontiguousarray(p).tobytes() for p in policy.params)).hexdigest()
    header = dict(schema=SCHEMA, split=split, commit=commit, dirty=dirty, plan=plan_sha,
                  duration_s=duration_s, bc_weights=weights)
    with _locked(checkpoint) if checkpoint is not None else nullcontext():
        records = [] if checkpoint is None else _resume(checkpoint, header, len(jobs), dirty is False)
        resumed = len(records)
        if [tuple(r[k] for k in ("mesh", "seed", "scenario", "arm")) for r in records] != [
                astuple(job) for job in jobs[:resumed]]:
            raise SystemExit(f"{checkpoint} does not follow the plan")
        if checkpoint is not None:
            # The accepted prefix, without a line cut off by a crash.
            _write(checkpoint, "".join(json.dumps(x) + "\n" for x in [header, *records]))
        print(f"{split}: {len(jobs)} unique episodes on {workers} workers, {resumed} already done",
              file=sys.stderr, flush=True)

        pending = [(job, faults[job.mesh, job.seed, job.scenario]) for job in jobs[resumed:]]
        clock = perf_counter()
        waiting = []  # failures are kept once another episode succeeds
        with closing(run_jobs(pending, workers, policy, duration_s)) as finished:
            for i, record in enumerate(finished, 1):
                waiting.append(record)
                if record["failed"] and len(waiting) == MAX_FAILURES_IN_A_ROW:
                    raise SystemExit(f"Stopped after {len(waiting)} failures in a row, which are not "
                                     f"recorded. Fix the machine and resume. Last: {record['error']}")
                if not record["failed"] or i == len(pending):
                    records += waiting
                    if checkpoint is not None:
                        with checkpoint.open("a") as log:
                            log.writelines(json.dumps(r, allow_nan=False) + "\n" for r in waiting)
                    waiting = []
                if i % 50 == 0 or i == len(pending):
                    left = (perf_counter() - clock) / i * (len(pending) - i)
                    print(f"{resumed + i}/{len(jobs)} episodes, about {left / 60:.1f} min left",
                          file=sys.stderr, flush=True)

    # Workers read the source as they start, so it must not have moved meanwhile.
    unchanged = _git_state() == (commit, dirty)
    first_seeds = {mesh: base for mesh, (base, _) in V5_SPLIT_SEEDS[split].items()}
    full = analyze(records, first_seeds)
    sensitivity = analyze(records, first_seeds, EXPOSED_SEEDS)
    return dict(
        schema=SCHEMA, split=split, frozen_commit=commit, git_dirty=dirty,
        dirty_override=bool(allow_dirty and dirty is not False), frozen_tag=FROZEN_TAG if tagged else None,
        untagged_override=bool(allow_untagged and not tagged),
        source_unchanged_during_run=unchanged, resumed_episodes=resumed,
        seeds={mesh: [r.start, r.stop - 1] if r else None for mesh, r in ranges.items()},
        exposed_seeds=list(EXPOSED_SEEDS), workers=workers, duration_s=duration_s,
        wall_time_s=perf_counter() - started, unique_episodes=len(jobs), requested_by_block=sizes,
        withheld=[] if split == "test" else list(V5_UNSEEN), plan_sha256=plan_sha,
        failed_episodes=[{k: r[k] for k in ("mesh", "seed", "scenario", "arm", "error")}
                         for r in records if r["failed"]],
        blackout_timer_s=BLACKOUT_TIMEOUT_S, nogo_reserve_m=NOMINAL_RESERVE_M,
        calibration_sha256=hashlib.sha256(CALIBRATION_PATH.read_bytes()).hexdigest(),
        bc_weights_sha256=weights, gl_backend=os.environ.get("MUJOCO_GL"),
        arms={name: asdict(arm) for name, arm in ARMS.items()},
        mujoco=mujoco.__version__, numpy=np.__version__, scipy=scipy.__version__,
        python=platform.python_version(),
        statistics=dict(
            test="Two-sided exact McNemar, paired by seed and fault within mesh",
            correction="Holm-Bonferroni over H1 to H4, and over each secondary group",
            proportions="Wilson 95%", differences="Newcombe 1998 method 10, 95%, A minus B in points",
            odds_ratio="Matched pairs, A-only over B-only, exact 95%",
            failed_episodes="Scored against arm A in tests and against the judged arm in bars"),
        analysis=full, sensitivity_without_exposed_seeds=sensitivity,
        claimed=claimed(full, sensitivity), episodes=records)


# --- Text.

def _p(value) -> str:
    return "-" if value is None else f"{value:.2g}"


def _verdict(value) -> str:
    return {True: "PASS", False: "FAIL", None: "NOT EVALUATED"}[value]


def _share(r: dict) -> str:
    if not r["n"]:
        return "no data"
    return f"{r['k']}/{r['n']} = {r['pct']:.1f}% [{r['ci_low_pct']:.1f}, {r['ci_high_pct']:.1f}]"


def _observed(bar: dict) -> str:
    seen = bar["observed"]
    if bar["bar"] in (1, 3, 4):
        if not seen["n"]:
            return "no data"
        text = f"{seen['risk_difference_pp']:+.1f} [{seen['ci_low_pp']:+.1f}, {seen['ci_high_pp']:+.1f}] points"
        if bar["bar"] == 4:
            return text + (", a larger loss is not excluded" if seen["larger_loss_not_excluded"] else "")
        return f"{text}, Holm p {_p(seen['pvalue_holm'])}"
    if bar["bar"] != 6:
        return "; ".join(f"{name} {_share(r)}" for name, r in seen.items())
    return "; ".join(
        [f"{name} {_share(r)} from {r['seeds']} seeds" for name, r in seen["main"].items()]
        + [f"{name} {r['a']['k']} vs {r['b']['k']} of {r['n']}, {r['risk_difference_pp']:+.1f} "
           f"[{r['ci_low_pp']:+.1f}, {r['ci_high_pp']:+.1f}] points" for name, r in seen["ood"].items()])


def summary_markdown(report: dict) -> str:
    lines = [f"v5 {report['split']}: {report['unique_episodes']} episodes in "
             f"{report['wall_time_s'] / 60:.1f} min, {len(report['failed_episodes'])} failed, "
             f"{report['resumed_episodes']} resumed from an earlier session", ""]
    if report["split"] != "test":
        lines += ["Exploratory. Development seeds informed the design.", ""]
    for title, key in (("All seeds", "analysis"),
                       ("Without the exposed seeds", "sensitivity_without_exposed_seeds")):
        lines += [f"**{title}**", "", "| Hypothesis | Pairs | A | B | A only / B only | "
                  "Difference, points [95% CI] | p | Holm p | Conclusion |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|:-:|"]
        for name, row in report[key]["primary"].items():
            if not row["n"]:
                lines.append(f"| {name} | 0 | - | - | - | - | - | - | no data |")
                continue
            lines.append(
                f"| {name} | {row['n']} of {row['paired_episodes']} | {row['a']['k']}/{row['n']} | "
                f"{row['b']['k']}/{row['n']} | {row['a_only']} / {row['b_only']} | "
                f"{row['risk_difference_pp']:+.1f} [{row['ci_low_pp']:+.1f}, {row['ci_high_pp']:+.1f}] | "
                f"{_p(row['pvalue'])} | {_p(row['pvalue_holm'])} | {row['conclusion']}"
                f"{', underpowered' if row.get('underpowered') else ''} |")
        lines += ["", "| Bar | Threshold | Observed [95% CI] | Result |", "|---|---|---|:-:|"]
        lines += [f"| {b['bar']}. {b['name']} | {b['threshold']} | {_observed(b)} | {_verdict(b['passed'])} |"
                  for b in report[key]["pass_bars"]]
        lines.append("")
    changed = [name for name, c in report["claimed"].items() if c["changed"]]
    lines.append("Conclusions and bars changed by the exposed seeds, claimed without them: "
                 + (", ".join(changed) if changed else "none"))
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=tuple(V5_SPLIT_SEEDS), default="dev")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--fast", type=int, help="First n fast seeds, dev split only")
    parser.add_argument("--hires", type=int, help="First n hires seeds, dev split only")
    parser.add_argument("--output", type=Path,
                        help="Default results/benchmark_results_v5_<split>.json in the repository")
    parser.add_argument("--checkpoint", type=Path,
                        help="Default .work/v5_<split>.jsonl in the repository. Resumes the same plan "
                             "at the same clean commit")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="Run the held-out split from uncommitted source. Recorded in the report")
    parser.add_argument("--allow-untagged", action="store_true",
                        help=f"Run the held-out split from a commit without the tag {FROZEN_TAG}. "
                             "Recorded in the report")
    args = parser.parse_args(argv)
    output = args.output or report_path(args.split)
    checkpoint = args.checkpoint or ROOT / ".work" / f"v5_{args.split}.jsonl"
    try:
        seed_ranges(args.split, args.fast, args.hires)
    except ValueError as error:
        parser.error(str(error))
    report = run(args.split, workers=args.workers, fast=args.fast, hires=args.hires, output=output,
                 checkpoint=checkpoint, allow_dirty=args.allow_dirty, allow_untagged=args.allow_untagged)
    if args.split == "test" and output.exists():
        raise SystemExit(f"{output} appeared during the run and is kept. The episodes are in {checkpoint}")
    _write(output, json.dumps(report, indent=1, allow_nan=False) + "\n")
    print(summary_markdown(report))
    print(f"\nSaved {output}")


if __name__ == "__main__":
    main()
