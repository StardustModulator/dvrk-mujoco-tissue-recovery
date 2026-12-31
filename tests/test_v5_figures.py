"""The v5 plate and the README repeat the frozen report."""
import copy
from itertools import combinations
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from PIL import Image, ImageChops
import pytest

from dvrk_tissue_recovery.bench import ink, v5_figures as fig

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "results" / "benchmark_results_v5_test.json"
README = ROOT / "README.md"
EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F]")


@pytest.fixture(scope="module")
def report():
    return json.loads(REPORT.read_text())


@pytest.fixture
def drawn(report, tmp_path, monkeypatch):
    """Every string on the plate with its box in sheet pixels."""
    texts = []
    original = ink.Sheet.text

    def record(self, x, y, value, size=17, color=ink.INK, *, bold=False, role="ui", anchor="lm"):
        box = self.draw.textbbox((2*x, 2*y), value, font=ink._font(role, 2*size, bold), anchor=anchor)
        texts.append((value, size, tuple(v / 2 for v in box)))
        original(self, x, y, value, size, color, bold=bold, role=role, anchor=anchor)

    monkeypatch.setattr(ink.Sheet, "text", record)
    fig.render(report, tmp_path / "plate.png")
    return texts


def test_generator_writes_a_valid_png_without_a_simulator(tmp_path):
    output = tmp_path / "figure.png"
    code = """
import sys
from dvrk_tissue_recovery.bench.v5_figures import main
main()
assert "mujoco" not in sys.modules
"""
    done = subprocess.run(
        [sys.executable, "-W", "error", "-c", code, "--input", str(REPORT), "--output", str(output)],
        check=True, cwd=tmp_path, capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    assert done.stderr == ""
    with Image.open(output) as figure:
        assert figure.format == "PNG" and figure.size == tuple(2 * v for v in fig.SIZE)
        figure.verify()


def _needs_design_fonts():
    if "DejaVu" in ink._face("ui", False) or "DejaVu" in ink._face("mono", False):
        pytest.skip("The published plate uses the design-system fonts")


def test_published_plate_is_a_valid_png():
    with Image.open(ROOT / fig.DEFAULT_OUTPUT) as figure:
        assert figure.format == "PNG" and figure.size == tuple(2 * v for v in fig.SIZE)
        figure.verify()


def test_published_plate_is_up_to_date(report, tmp_path):
    _needs_design_fonts()
    fresh = fig.render(report, tmp_path / "plate.png")
    # A quarter of the size, so that another font rasterizer does not matter.
    a, b = (Image.open(path).convert("L").reduce(4) for path in (ROOT / fig.DEFAULT_OUTPUT, fresh))
    assert ImageChops.difference(a, b).getextrema()[1] < 48


def _row(drawn, label, left):
    """The label and every string to its right on the same line of one panel."""
    x, top, _, bottom = next(box for value, _, box in drawn
                             if value == label and left <= box[0] < left + fig.WIDTH)
    middle = (top + bottom) / 2
    cells = [(box[0], value) for value, _, box in drawn
             if box[1] < middle < box[3] and x <= box[0] < left + fig.WIDTH]
    return [value for _, value in sorted(cells)]


def test_each_count_stands_beside_its_own_label(drawn, report):
    analysis = report["analysis"]
    for name, _, *arms in fig.NULLS:
        test = analysis["primary"][name]
        for arm, side in zip(arms, "ab"):
            assert _row(drawn, arm, fig.RIGHT)[1].startswith(f"{test[side]['k']}/{test['n']} = ")
    for name, row in fig.stress_rows(report).items():
        test, yields = row["completed"], row["yielded"]
        assert _row(drawn, fig.FAMILIES[name], fig.LEFT)[1:] == [
            f"{test['a']['k']}/{test['n']}", f"{test['b']['k']}/{test['n']}",
            f"{yields['a']['k']} vs {yields['b']['k']}", fig.pvalue(test["pvalue_holm"])]
    for arm, label, *_ in fig.REGISTRATION:
        entry = fig.registration_rows(report)[arm]["entry"]
        assert f"{entry['k']}/{entry['n']}" in _row(drawn, label, fig.LEFT)


def test_headlines_are_refused_over_a_report_that_disagrees(report, tmp_path):
    for name, change in (("H1", {"conclusion": "A better"}), ("H2", {"supported": False})):
        changed = copy.deepcopy(report)
        changed["analysis"]["primary"][name].update(change)
        with pytest.raises(ValueError, match="headlines"):
            fig.render(changed, tmp_path / "plate.png")


def test_plate_shows_the_reported_values(drawn, report):
    text = "\n".join(value for value, _, _ in drawn).replace("\N{MINUS SIGN}", "-")
    primary = report["analysis"]["primary"]
    h2 = primary["H2"]
    assert (h2["a"]["k"], h2["b"]["k"], h2["n"]) == (0, 39, 106)
    for expected in ("0/106", "39/106", "-36.8 points", "[-46.3, -27.5]", "Holm p = 1.5e-11",
                     "+0.6 [-2.0, +3.5]", "5 pass, 1 fails", "N = 177 seeds", "0 of 11 verdicts change",
                     "v5.0-frozen (7f2f5a5), git_dirty=false, 1,874 episodes, 0 failed"):
        assert expected in text
    assert [value for value, _, _ in drawn if value in ("PASS", "FAIL")] == ["FAIL"] + 5 * ["PASS"]


def test_every_family_and_mode_comes_from_the_report(report):
    stress = fig.stress_rows(report)
    episodes = report["episodes"]
    for name, row in stress.items():
        suffix, scenario = ("_alt_seal", "wet_friction_sweep") if name == "alt_seal_curve" else ("", name)
        for side, arm in zip("ab", ("sensorless", "backoff")):
            runs = [e["metrics"] for e in episodes
                    if (e["arm"], e["scenario"]) == (arm + suffix, scenario)]
            assert len(runs) == row["completed"]["n"] == row["yielded"]["n"]
            assert row["completed"][side]["k"] == sum(m["completed"] for m in runs)
            assert row["yielded"][side]["k"] == sum(m["plastic_yield_violated"] for m in runs)
    for arm, row in fig.registration_rows(report).items():
        runs = [e for e in episodes if (e["arm"], e["scenario"]) == (arm, "vessel_shift")]
        # Moving along y slides the vessel along its own axis.
        out = [e for e in runs if (e["fault"]["vessel_shift_xyz_m"][0] ** 2
                                   + e["fault"]["vessel_shift_xyz_m"][2] ** 2) > .0005 ** 2]
        assert (row["entry"]["k"], row["entry"]["n"]) == (
            sum(e["metrics"]["nogo_violated"] for e in out), len(out))
        assert (row["completed"]["k"], row["completed"]["n"]) == (
            sum(e["metrics"]["completed"] for e in runs), len(runs))
    assert fig.observer_yields(report) == (0, 0)


def test_only_the_clean_tagged_run_is_called_frozen(report):
    assert fig.run_label(report) == "FROZEN HELD-OUT RUN (v5.0-frozen, 7f2f5a5)"
    for change in ({"git_dirty": True}, {"split": "dev"}, {"frozen_tag": None}):
        assert "NOT FROZEN" in fig.run_label({**report, **change})


def test_a_bar_that_depends_on_the_exposed_seeds_is_not_drawn(report, tmp_path):
    changed = copy.deepcopy(report)
    changed["sensitivity_without_exposed_seeds"]["pass_bars"][0]["passed"] = True
    with pytest.raises(ValueError, match="two different outcomes"):
        fig.render(changed, tmp_path / "plate.png")


def test_labels_are_readable_and_never_overlap(drawn):
    _needs_design_fonts()
    width, height = fig.SIZE
    for value, size, (left, top, right, bottom) in drawn:
        assert size >= fig.SMALL, value
        assert 26 <= left and right <= width - 26 and 0 <= top and bottom <= height, value
        if fig.TOP < top < fig.BOTTOM:  # inside its own panel
            edge = fig.LEFT if left < fig.RIGHT else fig.RIGHT
            assert edge + 20 <= left and right <= edge + fig.WIDTH - 20, value
    for (a, _, p), (b, _, q) in combinations(drawn, 2):
        assert p[2] <= q[0] or q[2] <= p[0] or p[3] <= q[1] or q[3] <= p[1], (a, b)


def test_readme_tables_match_the_report(report):
    readme = README.read_text()

    def difference(row):
        return (f"{row['risk_difference_pp']:+.1f} "
                f"[{row['ci_low_pp']:+.1f}, {row['ci_high_pp']:+.1f}]")

    for part in ("analysis", "sensitivity_without_exposed_seeds"):
        for name, row in report[part]["primary"].items():
            line = next(li for li in readme.splitlines()
                        if li.startswith(f"| **{name}**") and f"| {row['n']} |" in li)
            for cell in (f"{row['a']['k']}/{row['n']}", f"{row['b']['k']}/{row['n']}",
                         f"| {row['a_only']} / {row['b_only']} |", difference(row),
                         f"| {fig.pvalue(row['pvalue_holm'])} |"):
                assert cell in line, (part, name, cell)
    for name, row in report["analysis"]["secondary"]["out_of_distribution"].items():
        line = next(li for li in readme.splitlines() if li.startswith(f"| `{name}` |"))
        assert f"{row['a']['k']}/{row['n']}" in line and f"{row['b']['k']}/{row['n']}" in line
        assert difference(row) in line and f"| {fig.pvalue(row['pvalue_holm'])} |" in line
    for bar in report["analysis"]["pass_bars"]:
        lines = [li for li in readme.splitlines() if li.startswith(f"| {bar['bar']} |")]
        assert len(lines) == 2
        assert all(("PASS" if bar["passed"] else "**FAIL**") in li for li in lines)


def test_readme_has_no_emoji_and_its_local_links_exist():
    readme = README.read_text()
    assert not EMOJI.search(readme)
    assert not EMOJI.search(Path(fig.__file__).read_text())
    for target in re.findall(r"\]\(([^)#]+)[^)]*\)", readme):
        if not target.startswith("http"):
            assert (ROOT / target).exists(), target
