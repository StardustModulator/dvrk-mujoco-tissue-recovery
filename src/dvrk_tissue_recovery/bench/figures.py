"""Regenerate the four-panel benchmark plate from the sweep JSON, without MuJoCo.

    python -m dvrk_tissue_recovery.bench.figures
"""
from __future__ import annotations

import argparse
import json
from math import ceil, floor, isfinite, log10
from pathlib import Path

from .ink import BLUE, CARD, GREEN, INK, MUTED, RULE, RUST, TINT, Sheet

DEFAULT_INPUT = Path("results/benchmark_results_test.json")
# Clean, tagged held-out runs that may carry the FROZEN header badge.
FROZEN_TAGS = {
    "61f7693d788e45e6b406a77c786ebdc35345acb4": "v3.0-frozen",
    "e3474931d0da2f822c3ecf102bdd472ab7e43b91": "v4.0-frozen",
}
V4_FROZEN_SHA = "e3474931d0da2f822c3ecf102bdd472ab7e43b91"
# Comparators that kept the original direct regrasp (staged_regrasp=False or the
# reactive 1.4 mm bite with no clearance) in the v4 held-out run.
DIRECT_REGRASP = {"qp_supervisor_direct", "reactive_admittance", "simple_backoff_stop"}
# Method keys renamed since a report was frozen. Map them on load, so the
# published JSON never has to change.
RENAMED_METHODS = {"strip_rules_only": "qp_supervisor_direct"}
SENSORLESS = "sensorless_cbf_recovery"
ORACLE = "dv5_wrist_ft_cbf"
LEGACY_ORACLE = "oracle_dv5_cbf_recovery"
METHODS = {
    "unconstrained_bc": "Unconstrained BC",
    "raw_bc_cbf": "Raw BC + CBF",
    "bc_cbf_recovery": "BC + CBF recovery",
    "qp_supervisor_direct": "QP supervisor, direct",
    "reactive_admittance": "Reactive admittance",
    "simple_backoff_stop": "Backoff + stop",
    "cbf_no_recovery": "CBF without recovery",
    SENSORLESS: "Sensorless recovery",
    ORACLE: "DV5 wrist F/T + CBF",
}
MESHES = (("fast", "Fast", BLUE), ("hires", "High resolution", GREEN))
CHANNELS = {
    "motor_only": "Motor only",
    "rgb_only": "RGB only",
    "fused_sensorless": "Sensorless fusion",
    "oracle_dv5": "DV5 oracle",
}
LEFT, RIGHT, WIDTH = 34, 910, 856
PLOT_TOP, PLOT_BOTTOM = 272, 594


def _method_rows(summary):
    """Use the report's actual arms for either the archived or current sweep."""
    labels = METHODS
    if LEGACY_ORACLE in summary["fast"]:
        labels = {**METHODS, LEGACY_ORACLE: "DV5 oracle + CBF",
                  "rewind_il": "Conformal rewind", "cbf_no_recovery": "CBF only"}
    spacing = (PLOT_BOTTOM - PLOT_TOP) / len(summary["fast"])
    return [(method, labels[method], round(PLOT_TOP + (i + .5) * spacing))
            for i, method in enumerate(summary["fast"])]


def _panel(p, x, y, number, icon, title, caption, bottom):
    p.card(x, y, x + WIDTH, bottom)
    p.icon(x+37, y+37, icon, BLUE, 29)
    p.text(x+68, y+37, title, 29, bold=True)
    p.mono(x+WIDTH-26, y+37, f"FIG. 0{number}", 17, BLUE, bold=True, anchor="rm")
    p.text(x+26, y+80, caption, 19, MUTED)
    p.line([(x+26, y+106), (x+WIDTH-26, y+106)], RULE, 1)


def _summary(report):
    return {mesh: {RENAMED_METHODS.get(row["method"], row["method"]): row["metrics"]
                   for row in report[mesh]["summary"]}
            for mesh, _, _ in MESHES}


def _interval(metric):
    """Keep an empty denominator distinct from an observed zero rate."""
    if metric["n"] == 0:
        return None
    bounds = ("lower", "upper") if "lower" in metric else ("low", "high")
    values = tuple(metric[key] for key in ("estimate", *bounds))
    if not all(isfinite(v) for v in values):
        raise ValueError("Expected finite estimates and confidence limits")
    return values


def _method_labels(p, x, rows):
    half = min(20, (PLOT_BOTTOM - PLOT_TOP) // (2 * len(rows)))
    for method, name, y in rows:
        if method == SENSORLESS:
            p.box(x+11, y-half, x+WIDTH-11, y+half, TINT[BLUE], None)
        p.text(x+26, y, name, 20, BLUE if method == SENSORLESS else INK,
               bold=method == SENSORLESS)


def _completion(p, summary, confidence, report):
    x = LEFT
    rows = _method_rows(summary)
    direct = (report.get("frozen_commit_sha") == V4_FROZEN_SHA
              and any(method in DIRECT_REGRASP for method, _, _ in rows))
    caption = f"Protective stops count as incomplete. Whiskers show {confidence} intervals."
    if direct:
        caption = (f"Protective stops count as incomplete. {confidence} whiskers."
                   " * = direct regrasp.")
    _panel(p, x, 122, 1, "crosshair", "Overall completion", caption, 628)
    rows = [(method, f"{name} *" if direct and method in DIRECT_REGRASP else name, y)
            for method, name, y in rows]
    _method_labels(p, x, rows)
    left, right = x+291, x+621
    for v in range(0, 101, 25):
        a = left+(right-left)*v/100
        p.dash(a, PLOT_TOP, a, PLOT_BOTTOM, RULE)
        p.mono(a, 252, f"{v}%", 16, MUTED, anchor="mm")
    p.line([(left, PLOT_TOP), (left, PLOT_BOTTOM), (right, PLOT_BOTTOM)])
    for j, (mesh, _, color) in enumerate(MESHES):
        column = x+731+j*95
        p.mono(column, 252, ("FAST", "HI-RES")[j], 16, color, bold=True, anchor="rm")
        for method, _, y in rows:
            mean, low, high = _interval(summary[mesh][method]["completion_pct"])
            a, b, c = [left+(right-left)*v/100 for v in (low, mean, high)]
            h = y-9+j*18
            p.line([(a, h), (c, h)], color, 2)
            for edge in (a, c):
                p.line([(edge, h-5), (edge, h+5)], color, 1.5)
            if j == 0:
                p.circle(b, h, 6, color, color)
            else:
                p.box(b-5, h-5, b+5, h+5, CARD, color, 0, 2)
            p.mono(column, y, f"{mean:.1f}%", 20, color, bold=True, anchor="rm")


def _ceiling(value):
    """Round up the shared, zero-based scale for one physical quantity."""
    if value == 0:
        return 1.
    step = 10**(floor(log10(value))-1)
    return ceil(value/step)*step


def _loads(p, summary):
    x = RIGHT
    _panel(p, x, 122, 2, "activity", "Tissue loading",
           "Mean peak traction and force-time product (FTP) per episode.", 628)
    rows = _method_rows(summary)
    _method_labels(p, x, rows)
    for col, (key, name) in enumerate((("peak_traction_N", "Peak traction (N)"),
                                       ("force_time_product_Ns", "FTP (N·s)"))):
        left = x+274+col*290
        right = left+192
        p.text(left, 252, name, 19, bold=True)
        maximum = _ceiling(max(summary[mesh][method][key]["estimate"]
                               for method, _, _ in rows for mesh, _, _ in MESHES))
        p.line([(left, PLOT_TOP), (left, PLOT_BOTTOM)])
        for j, (mesh, _, color) in enumerate(MESHES):
            for method, _, y in rows:
                h = y-10+j*20
                value = summary[mesh][method][key]["estimate"]
                p.line([(left+1, h), (right, h)], RULE, 1)
                if value:
                    p.line([(left+1, h), (left+(right-left)*value/maximum, h)], color, 9)
                p.mono(left+265, h, f"{value:.2f}", 18, color, bold=True, anchor="rm")
        p.line([(left, PLOT_BOTTOM), (right, PLOT_BOTTOM)])
        p.mono(left, 610, "0.00", 16)
        p.mono(right, 610, f"{maximum:.2f}", 16, anchor="rm")


def _rate(p, right, y, metric, color, *, compact=False):
    values = _interval(metric)
    if values is None:
        p.mono(right, y, "No cases", 18, MUTED, anchor="rm")
        return
    value, lo, hi = values
    if compact:
        p.mono(right, y, f"{value:.1f}% [{lo:.1f}, {hi:.1f}] n={metric['n']}",
               14, color, bold=True, anchor="rm")
        return
    p.mono(right, y-10, f"{value:.1f}%  (n={metric['n']})", 18, color, bold=True, anchor="rm")
    p.mono(right, y+10, f"[{lo:.1f}, {hi:.1f}]", 16, MUTED, anchor="rm")


def _rase(p, summary, confidence):
    x = LEFT
    _panel(p, x, 650, 3, "shield", "Tier-2 protective stops",
           f"Stop rates for supervised methods with {confidence} intervals.", 1088)
    for pos, name in ((x+26, "Controller"), (x+267, "Mesh"),
                      (x+583, "TPR / Stop required"), (x+829, "FPR / No stop required")):
        p.text(pos, 782, name, 18, bold=True, anchor="rm" if pos > x+300 else "lm")
    supervised = [(method, name) for method, name, _ in _method_rows(summary)
                  if method in ("qp_supervisor_direct", "bc_cbf_recovery", "simple_backoff_stop",
                                SENSORLESS, ORACLE, LEGACY_ORACLE)]
    spacing = 141 // len(supervised)
    for i, (method, name) in enumerate(supervised):
        top = 802 + 2*i*spacing
        p.line([(x+26, top), (x+WIDTH-26, top)], RULE, 1)
        p.text(x+26, top+spacing, name, 20, BLUE if method == SENSORLESS else INK,
               bold=method == SENSORLESS)
        for j, (mesh, _, color) in enumerate(MESHES):
            y = top + spacing // 2 + spacing*j
            row = summary[mesh][method]
            p.mono(x+267, y, ("Fast", "Hi-res")[j], 18, color, bold=True)
            _rate(p, x+583, y, row["escalation_tpr_pct"], GREEN, compact=spacing < 42)
            _rate(p, x+829, y, row["escalation_fpr_pct"], RUST, compact=spacing < 42)


def _perception(report, summary):
    """Use the matched ablation subset only when supplied by the sweep."""
    paired = {}
    for mesh, _, _ in MESHES:
        section = report[mesh].get("perception_ablations")
        if section is None:
            continue
        paired[mesh] = {label: section["channels"][key]["force_rmse_N"]
                        for key, label in CHANNELS.items()}
        if any(m["n"] != section["paired_seeds"] for m in paired[mesh].values()):
            raise ValueError(f"Unpaired ablation results for {mesh}")
    if paired:
        if len(paired) != len(MESHES):
            raise ValueError("Missing ablations for one mesh")
        return paired, True
    # Earlier ribbon reports have the effort baseline and the two full recovery
    # arms. Raw motor effort is not a retrained motor-only estimator.
    return {mesh: {
        "Raw effort": rows[SENSORLESS]["raw_effort_rmse_N"],
        "Sensorless": rows[SENSORLESS]["force_rmse_N"],
        "DV5 oracle": rows[ORACLE if ORACLE in rows else LEGACY_ORACLE]["force_rmse_N"],
    } for mesh, rows in summary.items()}, False


def _error_table(p, rows, title, top, spacing):
    x = RIGHT
    p.text(x+26, top, title, 19, bold=True)
    p.line([(x+26, top+18), (x+WIDTH-26, top+18)], RULE, 1)
    for j, (mesh, label, color) in enumerate(MESHES):
        right = x+520+j*309
        n = next(iter(rows[mesh].values()))["n"]
        p.mono(right, top, f"{label} (n={n})", 17, color, bold=True, anchor="rm")
        for i, (name, metric) in enumerate(rows[mesh].items()):
            y = top + 18 + spacing//2 + i*spacing
            if j == 0:
                p.text(x+26, y, name, 19, bold="Sensorless" in name)
            mean, lo, hi = _interval(metric)
            p.mono(right-156, y, f"{mean:.2f}", 19, color, bold=True, anchor="rm")
            p.mono(right, y, f"[{lo:.2f}, {hi:.2f}]", 17, MUTED, anchor="rm")


def _error_caption(report, paired, confidence):
    """A low RGB-only error is not good control. State its task outcome beside it."""
    if not paired:
        return f"Mean episode RMSE (N) with {confidence} bootstrap intervals."
    rgb = report["hires"]["perception_ablations"]["channels"]["rgb_only"]
    done, peak = rgb["completion_pct"], rgb["peak_traction_N"]["estimate"]
    return (f"RMSE (N). RGB only, hi-res: {done['k']}/{done['n']} completions,"
            f" {peak:.3f} N peak traction.")


def _errors(p, report, summary, confidence):
    rows, paired = _perception(report, summary)
    caption = _error_caption(report, paired, confidence)
    _panel(p, RIGHT, 650, 4, "layers", "Force estimation error", caption, 1088)
    if paired and "nominal_force_rmse_N" in summary["fast"][SENSORLESS]:
        full = {mesh: {
            "Nominal observer": methods[SENSORLESS]["nominal_force_rmse_N"],
            "Sensorless fusion": methods[SENSORLESS]["force_rmse_N"],
            "DV5 wrist F/T oracle": methods[ORACLE]["force_rmse_N"],
        } for mesh, methods in summary.items()}
        _error_table(p, full, "All trials per method", 782, 33)
        _error_table(p, rows, "Paired subset", 924, 33)
    else:
        _error_table(p, rows, "Paired subset" if paired else "All trials per method", 782, 68)


def _split_label(report):
    """Only identify the clean, tagged test run as frozen."""
    sha = report.get("frozen_commit_sha")
    tag = FROZEN_TAGS.get(sha)
    if report.get("split") == "test" and tag and report.get("git_dirty") is False:
        return f"FROZEN TEST SPLIT ({tag}, {sha[:7]})"
    return f"{report['split'].upper()} SPLIT" if "split" in report else "ARCHIVED BENCHMARK"


def render_summary(report, output, *, source=DEFAULT_INPUT.name):
    """All measurements, sample counts and intervals come from a single report."""
    summary = _summary(report)
    confidence = f"{report['confidence']:.0%}"
    p = Sheet(1800, 1160)
    split = _split_label(report)
    p.mono(34, 30, f"{split}   /   CLASSIC PSM   /   {len(report['scenarios'])} SCENARIOS",
           18, BLUE, bold=True)
    p.text(32, 76, "dVRK tissue recovery benchmark", 42, bold=True)
    if "same first seeds in both resolutions" in report.get("allocation", ""):
        specimen = "Historical ribbon"
    elif all("vertices" in report[m] for m, _, _ in MESHES):
        specimen = "Anchored flap"
    else:
        specimen = None
    if specimen:
        p.text(950, 62, specimen, 26, BLUE, role="note", anchor="mm")
        p.line([(835, 86), (960, 82), (1064, 83)], BLUE)
    for j, (mesh, label, color) in enumerate(MESHES):
        x = 1114+310*j
        if j:
            p.box(x-6, 37, x+6, 49, CARD, color, 0, 2)
        else:
            p.circle(x, 43, 7, color, color)
        count = report[mesh]["paired_seeds"]
        p.text(x+20, 43, f"{label} (n={count})", 23, color, bold=True)
        first = report.get("first_hires_seed" if j else "first_seed")
        if first is not None:
            p.mono(x+20, 78, f"Seeds {first}–{first+count-1}", 18, INK)
    rates = confidence + (" Wilson" if "Wilson" in report.get("intervals", "") else " exact")
    _completion(p, summary, rates, report)
    _loads(p, summary)
    _rase(p, summary, rates)
    _errors(p, report, summary, confidence)
    p.mono(34, 1125, f"{split}   /   {source}", 17, MUTED)
    p.mono(1766, 1125, f"MuJoCo {report['mujoco']}   /   {report['duration_s']:g} s per trial"
           f"   /   {report['physics_hz']} Hz physics"
           f"   /   {report['control_hz']} Hz control", 17, MUTED, anchor="rm")
    output = Path(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    p.finish().save(output, compress_level=4)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=Path("demo/benchmark_summary.png"))
    args = parser.parse_args(argv)
    print(render_summary(json.loads(args.input.read_text()), args.output, source=args.input.name))


if __name__ == "__main__":
    main()
