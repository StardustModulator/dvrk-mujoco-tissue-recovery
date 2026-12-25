"""Episode-level inference. Each table row conditions on one scenario and method."""
from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from operator import index

import numpy as np
from scipy.stats import beta, binomtest, wilcoxon

from ..contracts import EpisodeMetrics


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Two-sided exact binomial interval, including the all/none cases."""
    k, n = index(k), index(n)
    if not 0 <= k <= n or n == 0 or not 0 < alpha < 1:
        raise ValueError("Require 0 <= k <= n, n > 0 and 0 < alpha < 1")
    low = 0. if not k else beta.ppf(alpha / 2, k, n - k + 1)
    high = 1. if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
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


def paired_wilcoxon_or_mcnemar(a, b) -> dict:
    """Two-sided paired test. Supply both vectors in the same seed order."""
    x, y = _vector(a), _vector(b)
    if x.shape != y.shape:
        raise ValueError("Paired samples must have the same length")
    if np.isin(x, [0, 1]).all() and np.isin(y, [0, 1]).all():
        a_only, b_only = int(sum(x > y)), int(sum(y > x))
        discordant = a_only + b_only
        p = binomtest(a_only, discordant).pvalue if discordant else 1.
        return dict(test="mcnemar", n=len(x), a_only=a_only, b_only=b_only,
                    statistic=min(a_only, b_only), pvalue=float(p))
    if np.array_equal(x, y):
        return dict(test="wilcoxon", n=len(x), statistic=0., pvalue=1.)
    result = wilcoxon(x, y, alternative="two-sided")
    return dict(test="wilcoxon", n=len(x), statistic=float(result.statistic),
                pvalue=float(result.pvalue))


# Units are part of the JSON keys as well as the human-readable column labels.
COLUMNS = {
    "completion_pct": "Task completion (%)",
    "plastic_yield_pct": "Plastic-yield violation (%)",
    "peak_traction_N": "Peak traction (N)",
    "force_time_product_Ns": "Force-Time Product (N*s)",
    "nogo_pct": "No-go violation (%)",
    "slip_pct": "Slip (%)",
    "recovery_pct": "Recovery (%)",
    "rase_pct": "RASE stop (%)",
    "raw_effort_rmse_N": "Raw effort RMSE (N)",
    "escalation_tpr_pct": "Escalation TPR (%)",
    "escalation_fpr_pct": "Escalation FPR (%)",
    "force_rmse_N": "Force RMSE (N)",
    "median_qp_ms": "Median QP time (ms)",
}


def _interval(values, *, percent=False, median=False):
    n = len(values)
    if not n:
        return dict(n=0, estimate=None, low=None, high=None)
    if percent:
        k = int(sum(values))
        low, high = clopper_pearson_ci(k, n)
        return dict(n=n, estimate=100 * k / n, low=100 * low, high=100 * high)
    if median:
        estimate, low, high = _percentile_ci(values, np.median, 2000, 0.05, 0)
    else:
        estimate, low, high = bootstrap_ci(values)
    return dict(n=n, estimate=estimate, low=low, high=high)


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
            "plastic_yield_pct": _interval([e.plastic_yield_violated for e in group], percent=True),
            "peak_traction_N": _interval([e.peak_traction_N for e in group]),
            "force_time_product_Ns": _interval([e.force_time_product_Ns for e in group]),
            "nogo_pct": _interval([e.nogo_violated for e in group], percent=True),
            "slip_pct": _interval([e.slip_occurred for e in group], percent=True),
            "rase_pct": _interval([e.rase_escalated for e in group], percent=True),
            "raw_effort_rmse_N": _interval([e.extra["raw_effort_rmse_N"] for e in group
                                            if "raw_effort_rmse_N" in e.extra]),
            "recovery_pct": _interval([e.recovered for e in group if e.slip_occurred], percent=True),
            "escalation_tpr_pct": _interval([e.true_positive_escalation for e in positive],
                                            percent=True),
            "escalation_fpr_pct": _interval([e.false_positive_escalation for e in negative],
                                            percent=True),
            "force_rmse_N": _interval([e.force_rmse_N for e in group]),
            "median_qp_ms": _interval([e.median_qp_ms for e in group
                                       if e.extra.get("qp_solves", True)], median=True),
        }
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
            cells.append("{estimate:.4g} [{low:.4g}, {high:.4g}] ({n})".format(**m)
                         if m["n"] else "—")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
