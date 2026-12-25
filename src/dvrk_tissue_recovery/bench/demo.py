"""Render synchronized camera and benchmark telemetry without a GUI."""
from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from ..contracts import RegimeEstimate, SafetyTier

WIDTH, HEIGHT, SPLIT = 1280, 720, 632
PANEL, GRID, INK, MUTED = "#0c1826", "#2a3d51", "#f1f6fd", "#a4bdd0"
TEAL, GOLD, RED, BLUE = "#60e1cd", "#ffc372", "#ff8b80", "#8bbaff"
TIERS = {
    SafetyTier.NOMINAL: ("NOMINAL", TEAL),
    SafetyTier.TIER1_RECOVERY: ("TIER-1 RECOVERY", GOLD),
    SafetyTier.TIER2_RASE_STOP: ("TIER-2 RASE STOP", RED),
}


@dataclass(frozen=True)
class Telemetry:
    """One synchronized frame. Supply dimensionless plastic strain, not raw m²."""
    time_s: float
    plastic_strain: np.ndarray
    tension_hat_N: float
    tension_uncertainty_N: float
    traction_N: float
    h_force: float
    h_strain: float
    force_time_product_Ns: float
    regime: RegimeEstimate
    safety_tier: SafetyTier
    tissue_outline_px: np.ndarray | None = None
    source: str = "CLOSED LOOP"
    axial_strain: np.ndarray | None = None
    events: tuple[tuple[str, float], ...] = ()
    cbf_active: bool = False


@lru_cache
def _font(size, bold):
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def _label(draw, x, y, text, color=INK, size=16, bold=False, anchor="lm"):
    draw.text((x, y), text, fill=color, font=_font(size, bold), anchor=anchor)


def tissue_perimeter(vertices):
    """Follow every boundary vertex, including the bowed free edge at the bite."""
    return np.concatenate((vertices[0], vertices[1:, -1], vertices[-1, -2::-1],
                           vertices[-2:0:-1, 0]))


def _camera(page, draw, frame, t):
    view = frame if isinstance(frame, Image.Image) else Image.fromarray(frame)
    # Use the same centre crop and scale for both camera and projected tissue.
    scale = max(SPLIT / view.width, HEIGHT / view.height)
    page.paste(ImageOps.fit(view.convert("RGB"), (SPLIT, HEIGHT)))
    if t.tissue_outline_px is not None:
        xy = np.asarray(t.tissue_outline_px) - np.array(view.size) / 2
        points = (xy * scale + [SPLIT / 2, HEIGHT / 2]).tolist()
        draw.line([tuple(p) for p in points + points[:1]], TEAL, 2)
    tier, color = TIERS[SafetyTier(t.safety_tier)]
    regime = RegimeEstimate(t.regime).value.replace("_", " ").upper()
    draw.rounded_rectangle((18, 18, 164, 55), radius=7, fill=PANEL)
    _label(draw, 91, 37, regime, TEAL, 15, True, "mm")
    draw.rounded_rectangle((405, 18, 614, 55), radius=7, fill=color)
    _label(draw, 510, 37, tier, PANEL, 16, True, "mm")
    if t.axial_strain is not None:
        if t.cbf_active:
            draw.rounded_rectangle((405, 64, 614, 99), radius=7, fill=BLUE)
            _label(draw, 510, 82, "CBF-QP ACTIVE", PANEL, 16, True, "mm")
        if t.events:
            top = 640 - 28 * len(t.events)
            draw.rounded_rectangle((18, top - 34, 276, 646), radius=9, fill=PANEL)
            _label(draw, 33, top - 14, "EPISODE EVENTS", MUTED, 13, True)
            for i, (event, time) in enumerate(t.events):
                y = top + 15 + 28 * i
                _label(draw, 33, y, f"{time:.2f} s", MUTED, 15)
                color = TEAL if event == "Hold recovered" else GOLD if i < 3 else INK
                _label(draw, 110, y, event, color, 17, True)
    draw.rectangle((0, 665, SPLIT, HEIGHT), fill=PANEL)
    _label(draw, 22, 693, "PSM  /  " + t.source, INK, 16, True)
    _label(draw, 610, 693, f"{t.time_s:06.3f} s", TEAL, 19, True, "rm")


def _heatmap(draw, t, limit, palette):
    peak = np.abs(t.plastic_strain).max()
    if t.axial_strain is not None:
        grid = np.abs(t.axial_strain)
        _label(draw, 660, 32, "AXIAL STRAIN", INK, 19, True)
        _label(draw, 840, 32, f"Peak  {grid.max():.2%}", MUTED)
        _label(draw, 1250, 32, f"Plastic peak  {peak:.2%}", GOLD, 17, True, "rm")
    else:
        grid = np.abs(t.plastic_strain)
        _label(draw, 660, 32, "PLASTIC STRAIN", INK, 19, True)
        _label(draw, 848, 32, "mjData.plastic", MUTED)
        _label(draw, 1250, 32, f"Peak  {peak:.2%}", GOLD, 17, True, "rm")
    y, x = grid.shape
    cells = np.rint(grid / limit * 255).astype(int)
    for (j, i), value in np.ndenumerate(cells):
        x0, x1 = 660 + i * 590 / x, 660 + (i + 1) * 590 / x
        y0, y1 = 60 + j * 118 / y, 60 + (j + 1) * 118 / y
        draw.rectangle((x0, y0, max(x0, x1 - 2), max(y0, y1 - 2)), fill=palette[value])
    _label(draw, 660, 198, "Free edge", MUTED, 14)
    _label(draw, 1250, 198, "Pinned edge", MUTED, 14, anchor="rm")
    _label(draw, 857, 198, "0%", MUTED, 14, anchor="rm")
    for i, color in enumerate(palette):
        draw.line((868 + 0.6 * i, 193, 868 + 0.6 * i, 203), color)
    _label(draw, 1032, 198, f"{limit:.2%}", MUTED, 14)


def _charts(data):
    """Precompute fixed scales so comparable traces never jump as new data arrive."""
    time = np.array([t.time_s for t in data])
    estimate, delta, true, hf, hs, ftp = np.array([
        (t.tension_hat_N, t.tension_uncertainty_N, t.traction_N, t.h_force,
         t.h_strain, t.force_time_product_Ns) for t in data]).T
    if not np.isfinite([time, estimate, delta, true, hf, hs, ftp]).all() or (delta < 0).any():
        raise ValueError("Invalid telemetry or negative uncertainty")
    if (np.diff(time) <= 0).any():
        raise ValueError("Timestamps must increase")
    xs = 719 + (time - time[0]) * 531 / (time[-1] - time[0] or 1.)
    charts = []
    for top, name, series, color, band in [
        (238, "Tension estimate ± ΔF (N)", estimate, TEAL, (estimate - delta, estimate + delta, true)),
        (350, "Force margin   h_force (N)", hf, BLUE, ()),
        (462, "Strain margin   h_strain", hs, GOLD, ()),
        (574, "Force-Time Product (N·s)", ftp, TEAL, ()),
    ]:
        lo = min(0., np.min((series, *band)))
        hi = max(0., np.max((series, *band)))
        if hi == lo:
            hi = 1.
        def project(y):
            return top + 88 - 58 * (y - lo) / (hi - lo)

        lines = [list(zip(xs, project(values))) for values in (series, *band)]
        charts.append((top, name, color, lo, hi, project(0), series, lines))
    return charts


def _plots(draw, charts, i, data):
    draw.line((660, 220, 1250, 220), GRID)
    for top, name, color, lo, hi, zero, series, lines in charts:
        _label(draw, 660, top, name, color, 16, True)
        _label(draw, 1250, top, f"{series[i]:.4f}", color, 16, True, "rm")
        for y, tick in [(top + 30, hi), (top + 88, lo)]:
            draw.line((719, y, 1250, y), GRID)
            _label(draw, 710, y, f"{tick:.3g}", MUTED, 13, anchor="rm")
        draw.line((719, zero, 1250, zero), "#486075")
        x, y = lines[0][i]
        draw.line((x, top + 30, x, top + 88), MUTED)
        if len(lines) > 1:
            _label(draw, 940, top, f"True traction  {data[i].traction_N:.4f} N", GOLD, 15)
            if i:
                draw.polygon(lines[1][:i+1] + lines[2][i::-1], "#205057")
                draw.line(lines[3][:i+1], GOLD, 2)
        if i:
            draw.line(lines[0][:i+1], color, 3)
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
    for f in (0., 0.25, 0.5, 0.75, 1.):
        time = data[0].time_s + f * (data[-1].time_s - data[0].time_s)
        _label(draw, 719 + 531*f, 691, f"{time:.2f} s", MUTED, 14, anchor="mm")


def render_split_screen_video(frames: Iterable, telemetry: Iterable[Telemetry | Mapping],
                              out_mp4: str | Path, fps: int = 60) -> Path:
    """Stream RGB arrays/PIL frames and one Telemetry record per frame to ffmpeg.

    Sample the camera and signals together at fps. The encoder never duplicates
    or drops frames. Video replaces the destination only on successful encoding.
    """
    data = [Telemetry(**t) if isinstance(t, Mapping) else t for t in telemetry]
    if not data or fps <= 0:
        raise ValueError("Need telemetry and a positive frame rate")
    charts = _charts(data)
    grids = [np.asarray(g) for t in data for g in (t.plastic_strain, t.axial_strain)
             if g is not None]
    if any(g.ndim != 2 or not g.size or not np.isfinite(g).all() for g in grids):
        raise ValueError("Strain must be a finite 2-D grid")
    limit = max(0.001, max(np.abs(g).max() for g in grids))
    from matplotlib import colormaps
    palette = [tuple(rgb) for rgb in colormaps["inferno"](np.linspace(.12, .98, 256),
                                                          bytes=True)[:, :3]]
    dest = Path(out_mp4)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        target = Path(tmp) / "render.mp4"
        command = ["ffmpeg", "-loglevel", "error", "-nostdin", "-f", "rawvideo",
                   "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(fps),
                   "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "veryfast",
                   "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(target)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            for i, (frame, t) in enumerate(zip(frames, data, strict=True)):
                page = Image.new("RGB", (WIDTH, HEIGHT), PANEL)
                draw = ImageDraw.Draw(page)
                _camera(page, draw, frame, t)
                _heatmap(draw, t, limit, palette)
                _plots(draw, charts, i, data)
                process.stdin.write(page.tobytes())
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)
        target.replace(dest)
    return dest


def main(argv=None):
    """Render a closed-loop recovery or one of the Gate 0 replays."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", "--output", type=Path, default=Path("dvrk-demo.mp4"))
    parser.add_argument("--mode", choices=("elastic", "slip", "plastic", "sensorless"), default="sensorless")
    args = parser.parse_args(argv)
    os.environ.setdefault("MUJOCO_GL", "egl")
    if args.mode == "sensorless":
        from .integration import render_sensorless
        render_sensorless(args.out)
    else:
        from .gate0 import render_trial
        render_trial(args.mode, args.out)


if __name__ == "__main__":
    main()
