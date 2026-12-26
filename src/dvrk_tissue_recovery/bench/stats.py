"""Episode-level inference. Each table row conditions on one scenario and method."""
from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from operator import index

import numpy as np
from scipy.stats import binomtest, wilcoxon

from ..contracts import EpisodeMetrics


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Two-sided Wilson score interval without continuity correction."""
    k, n = index(k), index(n)
    if not 0 <= k <= n or n == 0 or not 0 < alpha < 1:
        raise ValueError("Require 0 <= k <= n, n > 0 and 0 < alpha < 1")
    low, high = binomtest(k, n).proportion_ci(confidence_level=1 - alpha, method="wilson")
    return float(low), float(high)


def _vector(values):
    x = np.asarray(values, dtype=float)
    if not x.size or x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite vector")
    return x


def _percentile_ci(values, statistic, n_boot, alpha, seed):
    x = _vector(values)
    if n_boot < 1 or not 0 < alpha < 1:
        raise ValueError("Require n_boot > 0 and 0 < alpha < 1")
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    # Bound temporary memory even for large sweeps.
    batch = max(1, 1_000_000 // len(x))
    for i in range(0, n_boot, batch):
        block = boot[i:i + batch]
        block[:] = statistic(rng.choice(x, size=(len(block), len(x))), axis=1)
    low, high = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return float(statistic(x)), float(low), float(high)


def bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=0) -> tuple[float, float, float]:
    """Mean and seeded percentile bootstrap limits (a resampling approximation)."""
    return _percentile_ci(values, np.mean, n_boot, alpha, seed)


def paired_wilcoxon_or_mcnemar(a, b, *, binary=None) -> dict:
    """Two-sided paired test. Specify the endpoint type for degenerate samples."""
    x, y = _vector(a), _vector(b)
    if x.shape != y.shape:
        raise ValueError("Paired samples must have the same length")
    bits = np.isin(x, [0, 1]).all() and np.isin(y, [0, 1]).all()
    if binary and not bits:
        raise ValueError("McNemar requires binary outcomes")
    if binary or (binary is None and bits):
        a_only, b_only = int(sum(x > y)), int(sum(y > x))
        discordant = a_only + b_only
        p = binomtest(a_only, discordant, alternative="two-sided").pvalue if discordant else 1.
        return dict(test="mcnemar", n=len(x), a_only=a_only, b_only=b_only,
                    statistic=min(a_only, b_only), pvalue=float(p))
    # Drop zero differences before selecting the signed-rank null distribution.
    # All-zero plastic strain is still a continuous outcome.
    d = (x - y)[x != y]
    result = wilcoxon(d, alternative="two-sided") if len(d) else None
    return dict(test="wilcoxon", n=len(x), nonzero_pairs=len(d),
                statistic=float(result.statistic) if result else 0.,
                pvalue=float(result.pvalue) if result else 1.)


def holm_bonferroni(pvalues) -> list[float]:
    """Return step-down adjusted p-values in the original hypothesis order."""
    p = _vector(pvalues)
    if np.any((p < 0) | (p > 1)):
        raise ValueError("Expected p-values in [0, 1]")
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    scaled = p[order] * np.arange(len(p), 0, -1)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(scaled))
    return adjusted.tolist()


def paired_tests(episodes: Iterable[EpisodeMetrics], comparisons) -> list[dict]:
    """Pair by scenario and seed. Each endpoint on one mesh is a Holm family.

    The effect is the mean paired difference (A minus B) with a seeded
    percentile bootstrap over pairs. Binary differences use percentage points.
    """
    groups = defaultdict(dict)
    for e in episodes:
        key = e.scenario, e.seed
        if key in groups[e.method]:
            raise ValueError(f"Duplicate pair {e.method} {key}")
        groups[e.method][key] = e
    comparisons = list(comparisons)
    if not groups or not comparisons:
        raise ValueError("Expected episodes and at least one method comparison")
    keys = sorted(groups[comparisons[0][0]])
    methods = {method for pair in comparisons for method in pair}
    if not keys or any(sorted(groups[method]) != keys for method in methods):
        raise ValueError("Unmatched scenario/seed pairs")

    tests = []
    for metric in ("completed", "actual_slip_recovery", "rase_escalated", "peak_traction_N",
                   "force_time_product_Ns", "plastic_strain_max", "force_rmse_N"):
        field = {"plastic_strain_max": "max_plastic_strain",
                 "actual_slip_recovery": "recovered"}.get(metric, metric)
        binary = metric in ("completed", "actual_slip_recovery", "rase_escalated")
        values = {method: np.array([getattr(groups[method][k], field) for k in keys], dtype=float)
                  for method in methods}
        family = []
        for a, b in comparisons:
            x, y = values[a], values[b]
            if metric == "actual_slip_recovery":
                # Slip is a post-action event. Only common physical slips
                # are pairs. Marginal rates retain each arm's own denominator.
                both = [groups[a][k].slip_occurred and groups[b][k].slip_occurred for k in keys]
                x, y = x[both], y[both]
                if not len(x):
                    family.append(dict(metric=metric, method_a=a, method_b=b, test="mcnemar",
                                       n=0, pvalue=None, mean_difference=_interval([])))
                    continue
            result = paired_wilcoxon_or_mcnemar(x, y, binary=binary)
            delta = (x - y) * (100 if binary else 1)
            family.append(dict(metric=metric, method_a=a, method_b=b, **result,
                               mean_difference=_interval(delta)))
        # Keep empty comparisons in the planned family without reporting
        # an invented p-value for an unobserved endpoint.
        adjusted = holm_bonferroni([row["pvalue"] if row["n"] else 1. for row in family])
        for row, p in zip(family, adjusted, strict=True):
            row.update(pvalue_holm=p if row["n"] else None, significant_holm=p <= .05)
        tests.extend(family)
    return tests


# Units are part of the JSON keys as well as the human-readable column labels.
COLUMNS = {
    "completion_pct": "Task completion (%)",
    "recoverable_completion_pct": "Recoverable completion (%)",
    "plastic_yield_pct": "Plastic-yield violation (%)",
    "plastic_strain_max": "Maximum plastic strain",
    "peak_traction_N": "Peak traction (N)",
    "force_time_product_Ns": "Force-Time Product (N*s)",
    "nogo_pct": "No-go violation (%)",
    "slip_pct": "Slip (%)",
    "actual_slip_recovery": "Recovered among physical slips (%)",
    "rase_pct": "RASE stop (%)",
    "raw_effort_rmse_N": "Raw effort RMSE (N)",
    "escalation_tpr_pct": "Escalation TPR (%)",
    "escalation_fpr_pct": "Escalation FPR (%)",
    "time_to_escalation_s": "Time to Tier 2 (s)",
    "time_to_safe_stop_s": "Time to safe stop (s)",
    "nominal_force_rmse_N": "Nominal observer RMSE (N)",
    "force_rmse_N": "Force RMSE (N)",
    "median_qp_ms": "Median QP time (ms)",
}


def _interval(values, *, percent=False, median=False):
    n = len(values)
    if percent:
        k = int(sum(values))
        if not n:
            return dict(n=0, k=0, estimate=None, lower=None, upper=None)
        low, high = wilson_ci(k, n)
        return dict(n=n, k=k, estimate=100 * k / n, lower=100 * low, upper=100 * high)
    if not n:
        return dict(n=0, estimate=None, lower=None, upper=None)
    if median:
        estimate, low, high = _percentile_ci(values, np.median, 2000, 0.05, 0)
    else:
        estimate, low, high = bootstrap_ci(values)
    return dict(n=n, estimate=estimate, lower=low, upper=high)


def benchmark_table(episodes: Iterable[EpisodeMetrics]) -> list[dict]:
    """Return JSON-ready rows. Unobserved conditional rates are undefined.

    A ground-truth requires_stop label must include negatives and missed stops.
    Without it, flags on escalations alone cannot identify TPR or FPR.
    """
    grouped = defaultdict(list)
    seen = set()
    for e in episodes:
        key = e.scenario, e.method, e.seed
        if key in seen:
            raise ValueError(f"Duplicate episode {key}")
        seen.add(key)
        grouped[e.scenario, e.method].append(e)
    rows = []
    for (scenario, method), group in grouped.items():
        group.sort(key=lambda e: e.seed)
        positive = [e for e in group if e.extra.get("requires_stop") is True]
        negative = [e for e in group if e.extra.get("requires_stop") is False]
        metrics = {
            "completion_pct": _interval([e.completed for e in group], percent=True),
            "recoverable_completion_pct": _interval([e.completed for e in negative], percent=True),
            "plastic_yield_pct": _interval([e.plastic_yield_violated for e in group], percent=True),
            "plastic_strain_max": _interval([e.max_plastic_strain for e in group]),
            "peak_traction_N": _interval([e.peak_traction_N for e in group]),
            "force_time_product_Ns": _interval([e.force_time_product_Ns for e in group]),
            "nogo_pct": _interval([e.nogo_violated for e in group], percent=True),
            "slip_pct": _interval([e.slip_occurred for e in group], percent=True),
            "rase_pct": _interval([e.rase_escalated for e in group], percent=True),
            "raw_effort_rmse_N": _interval([e.extra["raw_effort_rmse_N"] for e in group
                                            if "raw_effort_rmse_N" in e.extra]),
            "actual_slip_recovery": _interval([e.recovered for e in group if e.slip_occurred],
                                               percent=True),
            "escalation_tpr_pct": _interval([e.true_positive_escalation for e in positive],
                                            percent=True),
            "escalation_fpr_pct": _interval([e.false_positive_escalation for e in negative],
                                            percent=True),
            "time_to_escalation_s": _interval([e.extra["time_to_escalation_s"] for e in positive
                                               if "time_to_escalation_s" in e.extra]),
            "time_to_safe_stop_s": _interval([e.extra["time_to_safe_stop_s"] for e in positive
                                              if "time_to_safe_stop_s" in e.extra]),
            "nominal_force_rmse_N": _interval([e.extra["nominal_force_rmse_N"] for e in group
                                               if "nominal_force_rmse_N" in e.extra]),
            "force_rmse_N": _interval([e.force_rmse_N for e in group]),
            "median_qp_ms": _interval([e.median_qp_ms for e in group
                                       if e.extra.get("qp_solves", True)], median=True),
        }
        metrics["recovery_pct"] = metrics["actual_slip_recovery"]  # v3 report readers
        rows.append(dict(scenario=scenario, method=method, episodes=len(group), metrics=metrics))
    return rows


def format_json(episodes: Iterable[EpisodeMetrics]) -> str:
    return json.dumps(dict(confidence=0.95, rows=benchmark_table(episodes)),
                      indent=2, allow_nan=False)


def format_markdown(episodes: Iterable[EpisodeMetrics]) -> str:
    """Format 95% CIs and the effective sample count in each cell."""
    columns = ["Scenario", "Method", "Episodes", *COLUMNS.values()]
    lines = ["Estimate [95% CI] (n). A dash indicates no eligible episodes.", "",
             "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in benchmark_table(episodes):
        cells = [row["scenario"], row["method"], str(row["episodes"])]
        for key in COLUMNS:
            m = row["metrics"][key]
            cells.append("{estimate:.4g} [{lower:.4g}, {upper:.4g}] ({n})".format(**m)
                         if m["n"] else "—")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
