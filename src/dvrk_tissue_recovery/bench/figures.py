"""Regenerate the four-panel benchmark plate from the sweep JSON, without MuJoCo.

    python -m dvrk_tissue_recovery.bench.figures
"""
from __future__ import annotations

import argparse
import json
from math import ceil, floor, isfinite, log10
from pathlib import Path

from .ink import BLUE, CARD, GREEN, INK, MUTED, RULE, RUST, TINT, Sheet

SENSORLESS = "sensorless_cbf_recovery"
ORACLE = "dv5_wrist_ft_cbf"
LEGACY_ORACLE = "oracle_dv5_cbf_recovery"
METHODS = {
    "unconstrained_bc": "Unconstrained BC",
    "raw_bc_cbf": "Raw BC + CBF",
    "strip_rules_only": "Strip rules + CBF",
    "reactive_admittance": "Reactive admittance",
    "cbf_no_recovery": "BC + strip + CBF",
    SENSORLESS: "Sensorless + CBF",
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


def _method_rows(summary):
    """Use the report's actual arms for either the archived or current sweep."""
    labels = METHODS
    if LEGACY_ORACLE in summary["fast"]:
        labels = {**METHODS, LEGACY_ORACLE: "DV5 oracle + CBF",
                  "rewind_il": "Conformal Rewind Baseline", "cbf_no_recovery": "CBF only"}
    spacing = 42 if len(summary["fast"]) > 5 else 61
    return [(method, labels[method], 304 + i * spacing)
            for i, method in enumerate(summary["fast"])]


def _panel(p, x, y, number, icon, title, caption, bottom):
    p.card(x, y, x + WIDTH, bottom)
    p.icon(x+37, y+37, icon, BLUE, 29)
    p.text(x+68, y+37, title, 29, bold=True)
    p.mono(x+WIDTH-26, y+37, f"FIG. 0{number}", 17, BLUE, bold=True, anchor="rm")
    p.text(x+26, y+80, caption, 19, MUTED)
    p.line([(x+26, y+106), (x+WIDTH-26, y+106)], RULE, 1)


def _summary(report):
    return {mesh: {row["method"]: row["metrics"] for row in report[mesh]["summary"]}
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
    for method, name, y in rows:
        if method == SENSORLESS:
            p.box(x+11, y-20, x+WIDTH-11, y+20, TINT[BLUE], None)
        p.text(x+26, y, name, 20, BLUE if method == SENSORLESS else INK,
               bold=method == SENSORLESS)


def _completion(p, summary, confidence):
    x = LEFT
    _panel(p, x, 122, 1, "crosshair", "Task completion",
           f"All trials, including protective stops. Whiskers show {confidence} intervals.", 614)
    rows = _method_rows(summary)
    _method_labels(p, x, rows)
    left, right = x+316, x+610
    for v in range(0, 101, 25):
        a = left+(right-left)*v/100
        p.dash(a, 277, a, 580, RULE)
        p.mono(a, 252, f"{v}%", 16, MUTED, anchor="mm")
    p.line([(left, 277), (left, 580), (right, 580)])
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
            p.mono(column, y, f"{mean:.3f}%", 18, color, bold=True, anchor="rm")


def _ceiling(value):
    """Round up the shared, zero-based scale for one physical quantity."""
    if value == 0:
        return 1.
    step = 10**(floor(log10(value))-1)
    return ceil(value/step)*step


def _loads(p, summary):
    x = RIGHT
    _panel(p, x, 122, 2, "activity", "Tissue loading",
           "Mean episode peak and force-time product (FTP). Both scales start at zero.", 614)
    rows = _method_rows(summary)
    _method_labels(p, x, rows)
    for col, (key, name) in enumerate((("peak_traction_N", "Peak traction (N)"),
                                       ("force_time_product_Ns", "FTP (N·s)"))):
        left = x+316+col*265
        right = left+165
        p.text(left, 252, name, 19, bold=True)
        maximum = _ceiling(max(summary[mesh][method][key]["estimate"]
                               for method, _, _ in rows for mesh, _, _ in MESHES))
        p.line([(left, 277), (left, 580)])
        for j, (mesh, _, color) in enumerate(MESHES):
            for method, _, y in rows:
                h = y-10+j*20
                value = summary[mesh][method][key]["estimate"]
                p.line([(left+1, h), (right, h)], RULE, 1)
                if value:
                    p.line([(left+1, h), (left+(right-left)*value/maximum, h)], color, 9)
                places = 4 if maximum < .1 else 3
                p.mono(left+248, h, f"{value:.{places}f}", 17, color, bold=True, anchor="rm")
        p.line([(left, 580), (right, 580)])
        p.mono(left, 596, "0", 15)
        p.mono(right, 596, f"{maximum:g}", 15, anchor="rm")


def _rate(p, right, y, metric, color):
    values = _interval(metric)
    if values is None:
        p.mono(right, y, "No cases", 18, MUTED, anchor="rm")
        return
    value, lo, hi = values
    p.mono(right, y-9, f"{value:.3f}%  (n={metric['n']})", 18, color, bold=True, anchor="rm")
    p.mono(right, y+15, f"[{lo:.3f}, {hi:.3f}]", 16, MUTED, anchor="rm")


def _rase(p, summary, confidence):
    x = LEFT
    _panel(p, x, 636, 3, "shield", "RASE escalation",
           f"Tier 2 stops by ground-truth requirement. Brackets give {confidence} intervals.", 1080)
    for pos, name in ((x+26, "Recovery controller"), (x+274, "Mesh"),
                      (x+590, "TPR  /  Stop required"), (x+829, "FPR  /  No stop required")):
        p.text(pos, 772, name, 18, bold=True, anchor="rm" if pos > x+300 else "lm")
    supervised = [(method, name) for method, name, _ in _method_rows(summary)
                  if method in ("strip_rules_only", SENSORLESS, ORACLE, LEGACY_ORACLE)]
    spacing = 46 if len(supervised) == 3 else 68
    for i, (method, name) in enumerate(supervised):
        for j, (mesh, _, color) in enumerate(MESHES):
            y = 792 + spacing // 2 + spacing*(2*i+j)
            row = summary[mesh][method]
            if j == 0:
                p.line([(x+26, y-spacing//2), (x+WIDTH-26, y-spacing//2)], RULE, 1)
            p.text(x+26, y, name, 20, bold=method == SENSORLESS)
            p.mono(x+274, y, ("Fast", "Hi-res")[j], 18, color, bold=True)
            _rate(p, x+590, y, row["escalation_tpr_pct"], GREEN)
            _rate(p, x+829, y, row["escalation_fpr_pct"], RUST)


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


def _errors(p, report, summary, confidence):
    x = RIGHT
    rows, paired = _perception(report, summary)
    caption = (f"Mean episode force RMSE (N) with {confidence} bootstrap intervals on paired seeds."
               if paired else "Force RMSE (N). This report has no separate motor-only or RGB-only trials.")
    _panel(p, x, 636, 4, "layers", "Perception ablations" if paired else "Perception comparison",
           caption, 1080)
    p.text(x+26, 772, "Input", 18, bold=True)
    for j, (mesh, label, color) in enumerate(MESHES):
        right = x+520+j*309
        n = next(iter(rows[mesh].values()))["n"]
        p.mono(right, 772, f"{label} (n={n})", 17, color, bold=True, anchor="rm")
        for i, (name, metric) in enumerate(rows[mesh].items()):
            y = 827 + i*64
            if j == 0:
                p.line([(x+26, y-33), (x+WIDTH-26, y-33)], RULE, 1)
                p.text(x+26, y, name, 20, bold="Sensorless" in name)
            mean, lo, hi = _interval(metric)
            p.mono(right-190, y, f"{mean:.4f}", 19, color, bold=True, anchor="rm")
            p.mono(right, y, f"[{lo:.4f}, {hi:.4f}]", 17, MUTED, anchor="rm")
    if not paired:
        p.line([(x+26, 992), (x+WIDTH-26, 992)], RULE, 1)
        p.text(x+26, 1034, f"Brackets show {confidence} bootstrap intervals for the mean episode RMSE.",
               18, MUTED)


def render_summary(report, output, *, source="benchmark_results.json"):
    """All measurements, sample counts and intervals come from a single report."""
    summary = _summary(report)
    confidence = f"{report['confidence']:.0%}"
    p = Sheet(1800, 1160)
    p.mono(34, 30, f"CLASSIC PSM   /   MUJOCO {report['mujoco']}   /   {len(report['scenarios'])} SCENARIOS",
           18, BLUE, bold=True)
    p.text(32, 76, "dVRK tissue recovery benchmark", 42, bold=True)
    if "same first seeds in both resolutions" in report.get("allocation", ""):
        specimen = "Historical ribbon"
    elif all("vertices" in report[m] for m, _, _ in MESHES):
        specimen = "Anchored flap"
    else:
        specimen = None
    if specimen:
        p.text(888, 62, specimen, 26, BLUE, role="note", anchor="mm")
        p.line([(773, 86), (898, 82), (1002, 83)], BLUE)
    for j, (mesh, label, color) in enumerate(MESHES):
        x = 1114+310*j
        if j:
            p.box(x-6, 37, x+6, 49, CARD, color, 0, 2)
        else:
            p.circle(x, 43, 7, color, color)
        p.text(x+20, 43, label, 23, color, bold=True)
        count = report[mesh]["paired_seeds"]
        p.mono(x+20, 78, f"{count} paired seed" + ("s" if count != 1 else ""), 18, INK)
    rates = confidence + (" Wilson" if "Wilson" in report.get("intervals", "") else " exact")
    _completion(p, summary, rates)
    _loads(p, summary)
    _rase(p, summary, rates)
    _errors(p, report, summary, confidence)
    p.mono(34, 1122, source, 17, MUTED)
    p.mono(1766, 1122, f"{report['duration_s']:g} s per trial   /   {report['physics_hz']} Hz physics"
           f"   /   {report['control_hz']} Hz control", 17, MUTED, anchor="rm")
    output = Path(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    p.finish().save(output, compress_level=4)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("benchmark_results.json"))
    parser.add_argument("--output", type=Path, default=Path("demo/benchmark_summary.png"))
    args = parser.parse_args(argv)
    print(render_summary(json.loads(args.input.read_text()), args.output, source=args.input.name))


if __name__ == "__main__":
    main()
