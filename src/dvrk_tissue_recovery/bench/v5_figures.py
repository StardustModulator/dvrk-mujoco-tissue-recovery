"""Draw the v5 summary plate from the frozen held-out report, without MuJoCo.

    python -m dvrk_tissue_recovery.bench.v5_figures

Every count, interval and p-value is read from the report. The headlines are fixed
text, so `render` refuses a report that they do not fit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .ink import BLUE, CARD, GOLD, GREEN, INK, MUTED, RULE, RUST, TINT, Sheet

DEFAULT_INPUT = Path("results/benchmark_results_v5_test.json")
DEFAULT_OUTPUT = Path("demo/v5_summary.png")
SIZE = (1800, 1530)
LEFT, RIGHT, WIDTH = 34, 910, 856
TOP, MIDDLE, SPLIT, BOTTOM = 166, 822, 846, 1476
# The design system asks for 11 pt at 1280 px, which is 20.6 px on this sheet.
SMALL = 21

REGISTRATION = (  # report arm, name, reserve and pose, color, filled
    ("sensorless", "v4_fixed", "planned pose, 0.5 mm reserve", RUST, False),
    ("rgb_online", "rgb_online", "RGB pose, reserve to 2.0 mm", GREEN, True),
    ("wide_margin", "always_wide_margin", "planned pose, 2.5 mm reserve", MUTED, False),
    ("oracle_pose", "oracle_pose", "true pose, simulation only", MUTED, False),
)
NULLS = (  # test, question, arm A, arm B
    ("H1", "Does sensorless beat backoff with the same regrasp?", "Sensorless", "Backoff + stop"),
    ("H3", "Does a recovery selector beat the fixed regrasp?", "Selector", "Fixed regrasp"),
    ("H4", "Does the BC policy beat the scripted reference?", "BC policy", "Scripted"),
)
FAMILIES = {
    "wet_friction_sweep": "Wet friction sweep",
    "material_ood": "Material OOD",
    "creep_stick_slip": "Creep stick-slip",
    "partial_bite_loss": "Partial bite loss",
    "slip_during_occlusion": "Slip during occlusion",
    "alt_seal_curve": "Alternative seal curve",
}
BARS = {
    1: ("H1 advantage", "Holm p < 0.05, sensorless better"),
    2: ("H2 entry rate", "at most 30%, all and toward path"),
    3: ("H2 change", "interval below 0, Holm p < 0.05"),
    4: ("Completion cost", "rgb_online loses at most 5 points"),
    5: ("False stops", "at most 5%, each of two arms"),
    6: ("Plastic yield", "0 in main, OOD at most backoff"),
}


# --- Reading the report.

def pvalue(p: float) -> str:
    if p >= .001:
        return f"{p:.2g}" if p < 1 else "1.0"
    digits, exponent = f"{p:.1e}".split("e")
    return f"{digits}e{int(exponent)}"


def signed(value: float) -> str:
    return f"{value:+.1f}".replace("-", "\N{MINUS SIGN}")


def interval(row: dict) -> str:
    return f"[{signed(row['ci_low_pp'])}, {signed(row['ci_high_pp'])}]"


def registration_rows(report: dict) -> dict[str, dict]:
    """Out-of-margin entries and overall completion of each arm on `vessel_shift`."""
    rows = {r["arm"]: r for r in report["analysis"]["rates"] if r["scenario"] == "vessel_shift"}
    return {arm: dict(entry=rows[arm]["event_conditioned"]["out_of_margin_entry"],
                      completed=rows[arm]["completed"]) for arm, *_ in REGISTRATION}


def stress_rows(report: dict) -> dict[str, dict]:
    """Completion and yield of both H1 arms in each out-of-distribution family."""
    analysis = report["analysis"]
    yields = next(b for b in analysis["pass_bars"] if b["bar"] == 6)["observed"]["ood"]
    tests = analysis["secondary"]["out_of_distribution"]
    if not tests.keys() == yields.keys() == FAMILIES.keys():
        raise ValueError("Unexpected out-of-distribution families")
    return {name: dict(completed=tests[name], yielded=yields[name]) for name in FAMILIES}


def observer_yields(report: dict) -> tuple[int, int]:
    """Yields with the refitted and the v4 observer on the seeds both of them ran."""
    ran = {(e["mesh"], e["seed"], e["scenario"], e["arm"]): e["metrics"]["plastic_yield_violated"]
           for e in report["episodes"] if e["arm"] in ("sensorless", "sensorless_uncalibrated")}
    legacy = [key[:3] for key in ran if key[3] == "sensorless_uncalibrated"]
    if len(legacy) != report["analysis"]["secondary"]["observer"]["calibrated_vs_uncalibrated"]["n"]:
        raise ValueError("Observer ablation does not match its test")
    return tuple(sum(ran[(*key, arm)] for key in legacy)
                 for arm in ("sensorless", "sensorless_uncalibrated"))


def regrasps(report: dict, arm: str, scenario: str) -> tuple[int, int]:
    """Episodes with at least one regrasp, and all episodes of this arm and family."""
    tries = [e["metrics"]["extra"]["retries"] for e in report["episodes"]
             if (e["arm"], e["scenario"]) == (arm, scenario)]
    return sum(n > 0 for n in tries), len(tries)


def bar_text(bar: dict) -> tuple[str, ...]:
    """The observed value of one pass bar, its interval and, for bar 6, the worst family."""
    seen = bar["observed"]
    if bar["bar"] in (1, 3, 4):
        return f"{signed(seen['risk_difference_pp'])} points", interval(seen)
    if bar["bar"] in (2, 5):
        rates = seen.values()
        return (", ".join(f"{r['k']}/{r['n']}" for r in rates),
                " ".join(f"[{r['ci_low_pct']:.1f}, {r['ci_high_pct']:.1f}]" for r in rates))
    worst = max(seen["ood"].values(), key=lambda r: (r["a"]["k"] - r["b"]["k"], r["a"]["k"]))
    high = max(r["ci_high_pct"] for r in seen["main"].values())
    return (", ".join(f"{r['k']}/{r['n']}" for r in seen["main"].values()),
            f"[0.0, {high:.1f}] of seeds", f"OOD {worst['a']['k']}/{worst['n']} vs {worst['b']['k']}/{worst['n']}")


def check_headlines(report: dict) -> None:
    """The titles state conclusions. Do not print them over a report that disagrees."""
    primary = report["analysis"]["primary"]
    ood = report["analysis"]["secondary"]["out_of_distribution"].values()
    if not (primary["H2"]["supported"]
            and all(primary[name]["conclusion"] == "not shown" for name, *_ in NULLS)
            and sum(test["pvalue_holm"] < .05 for test in ood) == 1):
        raise ValueError("The headlines do not fit this report")


def run_label(report: dict) -> str:
    """Only the clean, tagged held-out run may be called frozen."""
    if report["split"] == "test" and report["git_dirty"] is False and report["frozen_tag"]:
        return f"FROZEN HELD-OUT RUN ({report['frozen_tag']}, {report['frozen_commit'][:7]})"
    return f"{report['split'].upper()} SPLIT, NOT FROZEN"


# --- Drawing.

def _panel(p, x, top, bottom, number, icon, title, caption):
    p.card(x, top, x + WIDTH, bottom)
    p.icon(x+40, top+38, icon, BLUE, 29)
    p.text(x+70, top+38, title, 29, bold=True)
    p.mono(x+WIDTH-26, top+38, f"FIG. 0{number}", SMALL, BLUE, bold=True, anchor="rm")
    p.text(x+26, top+80, caption, SMALL, MUTED)
    p.line([(x+26, top+106), (x+WIDTH-26, top+106)], RULE, 1)


class _Axis:
    """A percentage scale with hairline grid and marks that carry Wilson intervals."""

    def __init__(self, p, left, right, labels, low, high, step):
        self.p, self.left, self.right, self.low, self.high = p, left, right, low, high
        self.ticks = range(low, high + 1, step)
        for v in self.ticks:
            p.mono(self.at(v), labels, f"{v}%", SMALL, anchor="mm")

    def grid(self, top, bottom):
        for v in self.ticks:
            self.p.line([(self.at(v), top), (self.at(v), bottom)], RULE, 1)

    def at(self, value):
        return self.left + (self.right-self.left) * (value-self.low) / (self.high-self.low)

    def mark(self, y, value, low, high, color, filled=True, radius=7):
        a, b, c = map(self.at, (low, value, high))
        self.p.line([(a, y), (c, y)], color, 2.5)
        for edge in (a, c):
            self.p.line([(edge, y-6), (edge, y+6)], color, 2)
        if filled:
            self.p.circle(b, y, radius, color, color)
        else:
            h = radius - 1
            self.p.box(b-h, y-h, b+h, y+h, CARD, color, 0, min(2.5, h/2))

    def share(self, y, row, color, filled=True, radius=7):
        self.mark(y, row["estimate"], row["lower"], row["upper"], color, filled, radius)


def _pill(p, right, y, passed):
    color = GREEN if passed else RUST
    p.box(right-98, y-17, right, y+17, TINT[color], color, 17)
    if passed:
        p.line([(right-85, y), (right-80, y+6), (right-71, y-6)], color, 2.5)
    else:
        p.line([(right-84, y-6), (right-72, y+6)], color, 2.5)
        p.line([(right-72, y-6), (right-84, y+6)], color, 2.5)
    p.mono(right-37, y, "PASS" if passed else "FAIL", SMALL, color, bold=True, anchor="mm")


def _registration(p, report):
    x, top = LEFT, TOP
    _panel(p, x, top, MIDDLE, 1, "crosshair", "Online registration prevents no-go entries",
           "Entries: vessel shifted over 0.5 mm across its axis. Completed: any shift.")
    first, spacing = top+188, 72
    end = first + 3*spacing + 34
    axis = _Axis(p, x+344, x+584, first-54, 0, 50, 25)
    p.box(x+11, first+spacing-33, x+WIDTH-11, first+spacing+33, TINT[GREEN], None)
    axis.grid(first-34, end)
    p.text(x+694, first-54, "Entries", SMALL, bold=True, anchor="rm")
    p.text(x+830, first-54, "Completed", SMALL, bold=True, anchor="rm")
    rows = registration_rows(report)
    for i, (arm, name, detail, color, filled) in enumerate(REGISTRATION):
        y = first + i*spacing
        entry, done = rows[arm]["entry"], rows[arm]["completed"]
        p.text(x+26, y-13, name, 23, bold=True)
        p.text(x+26, y+14, detail, SMALL, MUTED)
        axis.mark(y, entry["pct"], entry["ci_low_pct"], entry["ci_high_pct"], color, filled)
        p.mono(x+694, y-13, f"{entry['k']}/{entry['n']}", 22, INK, bold=True, anchor="rm")
        p.mono(x+694, y+14, f"{entry['pct']:.1f}%", SMALL, anchor="rm")
        p.mono(x+830, y, f"{done['k']}/{done['n']}", 22, INK, bold=True, anchor="rm")
    h2 = report["analysis"]["primary"]["H2"]
    cost = next(b for b in report["analysis"]["pass_bars"] if b["bar"] == 4)["observed"]
    y = end + 20
    p.line([(x+26, y), (x+WIDTH-26, y)], RULE, 1)
    p.text(x+26, y+44, f"{signed(h2['risk_difference_pp'])} points", 46, GREEN, bold=True)
    p.mono(x+26, y+88, f"95% {interval(h2)}", 22, INK)
    p.text(x+26, y+122, "rgb_online minus v4_fixed", SMALL, MUTED)
    p.text(x+372, y+32, f"H2 supported, Holm p = {pvalue(h2['pvalue_holm'])}", 24, bold=True)
    p.text(x+372, y+64, f"{h2['n']} pairs: {h2['a_only']} entries only with rgb_online,",
           SMALL, MUTED)
    p.text(x+372, y+91, f"{h2['b_only']} only with v4_fixed", SMALL, MUTED)
    p.text(x+372, y+122, f"Completion, {cost['n']} other pairs: "
           f"{signed(cost['risk_difference_pp'])} {interval(cost)}", SMALL, INK)


def _nulls(p, report):
    x, top = RIGHT, TOP
    _panel(p, x, top, MIDDLE, 2, "activity", "Three hypotheses came out null",
           "H1, H4: pulls completed. H3: slips recovered. A null result does not show equality.")
    first, spacing = top+158, 162
    axis = _Axis(p, x+240, x+590, first-24, 80, 100, 5)
    for i, (name, question, *arms) in enumerate(NULLS):
        row = report["analysis"]["primary"][name]
        y = first + i*spacing
        p.text(x+26, y+23, f"{name}  {question}", 23, bold=True)
        p.text(x+830, y+23, row["conclusion"], SMALL, RUST, bold=True, anchor="rm")
        axis.grid(y+44, y+108)
        for j, (arm, share, color) in enumerate(zip(arms, (row["a"], row["b"]), (BLUE, GOLD))):
            h = y + 60 + 32*j
            p.text(x+26, h, arm, SMALL)
            axis.share(h, share, color, not j)
            p.mono(x+830, h, f"{share['k']}/{share['n']} = {share['estimate']:.1f}%", SMALL, INK,
                   bold=True, anchor="rm")
        p.text(x+26, y+125, f"Difference {signed(row['risk_difference_pp'])} {interval(row)} points"
               f"     Only A / only B: {row['a_only']} / {row['b_only']}"
               f"     Holm p = {pvalue(row['pvalue_holm'])}", SMALL, MUTED)
        if i:
            p.line([(x+26, y-2), (x+WIDTH-26, y-2)], RULE, 1)


def _stress(p, report):
    x, top = LEFT, SPLIT
    rows = stress_rows(report)
    n = {row["completed"]["n"] for row in rows.values()}
    if len(n) != 1:
        raise ValueError("Expected the same number of pairs in every family")
    _panel(p, x, top, BOTTOM, 3, "alert", "Stress families, secondary: one difference",
           f"Pulls completed and plastic yields in {n.pop()} pairs. Filled: sensorless. Open: backoff.")
    first, spacing = top+202, 44
    last = first + 5*spacing
    axis = _Axis(p, x+258, x+420, first-48, 0, 100, 50)
    axis.grid(first-30, last+22)
    columns = (x+570, x+660, x+740, x+830)
    for right, title in zip(columns, ("Sensorless", "Backoff", "Yields", "Holm p")):
        p.text(right, first-48, title, SMALL, bold=True, anchor="rm")

    def draw(y, label, test, yields):
        clear = test["pvalue_holm"] < .05
        p.text(x+26, y, label, SMALL, bold=clear)
        # Small marks, so that a limit close to the estimate stays visible.
        axis.share(y-8, test["a"], BLUE, radius=3.5)
        axis.share(y+8, test["b"], GOLD, False, radius=4.5)
        for right, arm in zip(columns, "ab"):
            p.mono(right, y, f"{test[arm]['k']}/{test['n']}", SMALL, INK, bold=clear, anchor="rm")
        p.text(columns[2], y, " vs ".join(map(str, yields)), SMALL,
               RUST if any(yields) else INK, bold=any(yields), anchor="rm")
        p.mono(columns[3], y, pvalue(test["pvalue_holm"]), SMALL, INK, bold=clear, anchor="rm")

    for i, (name, label) in enumerate(FAMILIES.items()):
        row = rows[name]
        draw(first + i*spacing, label, row["completed"],
             [row["yielded"][arm]["k"] for arm in "ab"])
    y = last + 48
    p.line([(x+26, y-10), (x+WIDTH-26, y-10)], RULE, 1)
    p.text(x+26, y+16, "Sensorless only. Filled: refitted. Open: v4.", SMALL, MUTED)
    for right, title in zip(columns, ("Refitted", "v4")):
        p.text(right, y+16, title, SMALL, bold=True, anchor="rm")
    observer = report["analysis"]["secondary"]["observer"]["calibrated_vs_uncalibrated"]
    axis.grid(y+38, y+82)
    draw(y+60, "Mismatched observer", observer, observer_yields(report))
    slip = rows["slip_during_occlusion"]["completed"]
    tried, total = regrasps(report, "backoff", "slip_during_occlusion")
    p.line([(x+26, y+88), (x+WIDTH-26, y+88)], RULE, 1)
    p.text(x+26, y+112, f"Slip during occlusion: {signed(slip['risk_difference_pp'])} points "
           f"{interval(slip)}. Backoff regrasped in {tried}/{total}.", SMALL, INK)


def _scorecard(p, report):
    x, top = RIGHT, SPLIT
    full, without = report["analysis"], report["sensitivity_without_exposed_seeds"]
    passed = sum(b["passed"] for b in full["pass_bars"])
    changed = sum(c["changed"] for c in report["claimed"].values())
    _panel(p, x, top, BOTTOM, 4, "shield",
           f"Pre-registered pass bars: {passed} pass, {len(full['pass_bars'])-passed} fails",
           "Second line: 95% interval. Bars 5 and 6: v4_fixed, then rgb_online.")
    columns = (x+350, x+542)
    p.text(x+26, top+130, "Bar and threshold", SMALL, bold=True)
    for left, part in zip(columns, (full, without)):
        p.text(left, top+130, f"N = {part['paired_seeds']} seeds", SMALL, bold=True)
    first, spacing = top+178, 62
    for i, (bar, other) in enumerate(zip(full["pass_bars"], without["pass_bars"], strict=True)):
        y = first + i*spacing
        name, threshold = BARS[bar["bar"]]
        p.line([(x+26, y-30), (x+WIDTH-26, y-30)], RULE, 1)
        p.text(x+26, y-13, f"{bar['bar']}  {name}", 22, bold=True)
        p.text(x+26, y+13, threshold, SMALL, MUTED)
        if bar["passed"] != other["passed"]:
            raise ValueError("One result column cannot show two different outcomes")
        for left, value in zip(columns, (bar, other)):
            seen, *details = bar_text(value)
            p.text(left, y-13, seen, SMALL, INK, bold=True)
            for j, detail in enumerate(details):
                p.text(left, y+13+26*j, detail, SMALL, MUTED)
        _pill(p, x+830, y, bar["passed"])
    y = first + 6*spacing - 4  # below the extra line of bar 6
    p.box(x+20, y+4, x+WIDTH-20, BOTTOM-14, TINT[BLUE], None)
    y += (BOTTOM-10-y)/2 - 44
    p.icon(x+46, y+44, "lock", BLUE, 28)
    seeds = report["exposed_seeds"]
    p.text(x+76, y+30, f"N = {without['paired_seeds']} leaves out exposed seeds {seeds[0]}\N{EN DASH}"
           f"{seeds[-1]}: {changed} of {len(report['claimed'])} verdicts change", SMALL, INK, bold=True)
    p.text(x+76, y+58, f"{report['frozen_tag']} ({report['frozen_commit'][:7]}), "
           f"git_dirty={str(report['git_dirty']).lower()}, {report['unique_episodes']:,} episodes, "
           f"{len(report['failed_episodes'])} failed", SMALL, MUTED)


def render(report: dict, output: Path, *, source: str = DEFAULT_INPUT.name) -> Path:
    """Write the plate at twice the sheet size, 3600 px wide."""
    check_headlines(report)
    p = Sheet(*SIZE)
    p.mono(34, 32, f"{run_label(report)}   /   SIMULATION ONLY", SMALL, BLUE, bold=True)
    p.text(32, 82, "Finding the displaced vessel prevents no-go entries. Three other hypotheses are null.",
           40, bold=True)
    seeds = report["seeds"]
    spans = " and ".join(f"{a}\N{EN DASH}{b}" for a, b in seeds.values())
    p.text(34, 130, f"{report['analysis']['paired_seeds']} paired seeds ({spans}), "
           f"{report['unique_episodes']:,} episodes, run once. "
           "Filled marks: arm under test. Open marks: comparators. Whiskers: Wilson 95%.", 23, MUTED)
    _registration(p, report)
    _nulls(p, report)
    _stress(p, report)
    _scorecard(p, report)
    p.mono(34, 1505, source, SMALL)
    p.mono(1766, 1505, f"MuJoCo {report['mujoco']}   /   {report['duration_s']:g} s per episode"
           "   /   exact McNemar, Holm within each test family", SMALL, anchor="rm")
    output = Path(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    p.image.save(output, dpi=(300, 300), optimize=True)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    print(render(json.loads(args.input.read_text()), args.output, source=args.input.name))


if __name__ == "__main__":
    main()
