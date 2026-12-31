"""Render synchronized camera and benchmark telemetry without a GUI."""
from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageOps

from ..contracts import RegimeEstimate, SafetyTier
from .ink import BLUE, CARD, GOLD, GREEN, INK, MUTED, PAPER, RULE, RUST, TINT, Sheet

WIDTH, HEIGHT = 1280, 720  # independent single-camera API
MOVIE_SIZE = 1440, 810
# Ignored by git. The archived v3 clip in demo/ must not be overwritten.
DEFAULT_VIDEO = Path(".work/demo.mp4")
TIERS = {
    SafetyTier.NOMINAL: ("TIER-0 / NOMINAL", GREEN, "shield"),
    SafetyTier.TIER1_RECOVERY: ("dVRK TISSUE RECOVERY / TIER 1", GOLD, "alert"),
    SafetyTier.TIER2_RASE_STOP: ("dVRK TISSUE RECOVERY / TIER 2", RUST, "lock"),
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


def tissue_perimeter(vertices):
    """Follow every boundary vertex, including the bowed free edge at the bite."""
    return np.concatenate((vertices[0], vertices[1:, -1], vertices[-1, -2::-1],
                           vertices[-2:0:-1, 0]))


def _validate(data):
    for t in data:
        for g in (t.plastic_strain, t.axial_strain):
            if g is not None and (np.ndim(g) != 2 or not np.size(g) or not np.isfinite(g).all()):
                raise ValueError("Strain must be a finite 2-D grid")
        if not np.isfinite([t.time_s, t.tension_hat_N, t.tension_uncertainty_N, t.traction_N,
                            t.h_force, t.h_strain, t.force_time_product_Ns]).all() or (
                                t.tension_uncertainty_N < 0):
            raise ValueError("Invalid telemetry or negative uncertainty")
    if not data or any(b.time_s <= a.time_s for a, b in zip(data, data[1:])):
        raise ValueError("Need a nonempty sequence with increasing timestamps")


def _encode(pages, dest, size, fps, preview=None):
    """Stream losslessly composed frames. A failed render leaves the old video intact."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if fps <= 0:
        raise ValueError("Need a positive frame rate")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        target = Path(tmp) / "render.mp4"
        command = ["ffmpeg", "-loglevel", "error", "-nostdin", "-f", "rawvideo",
                   "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(fps),
                   "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast",
                   "-pix_fmt", "yuv420p", "-crf", "15", "-movflags", "+faststart", str(target)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            for page in pages:
                if page.size != size or page.mode != "RGB":
                    raise ValueError("Bad video frame")
                process.stdin.write(page.tobytes())
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)
        if preview is not None:
            # Extract the displayed frame after H.264 color conversion.
            subprocess.run(["ffmpeg", "-loglevel", "error", "-nostdin", "-i", str(target),
                            "-vf", f"select=eq(n\\,{preview})", "-frames:v", "1",
                            str(target.with_suffix(".png"))], check=True)
            target.with_suffix(".png").replace(dest.with_name("demo_preview.png"))
        target.replace(dest)
    return dest


def _tier(page, t, x, y, *, right=None):
    """Size the pill to its label. Give `right` to align the far edge instead of x."""
    label, accent, icon = TIERS[SafetyTier(t.safety_tier)]
    width = 62 + page.mono_width(label, 15, bold=True)
    if right is not None:
        x = right - width
    page.box(x, y-19, x+width, y+19, TINT[accent], accent, 19)
    page.icon(x+24, y, icon, accent, 22)
    page.mono(x+44, y, label, 15, INK, bold=True)


def _traction(page, data, i, limit, duration, *, x=30, y=523, width=902, upper=4):
    """Common axes across both acts. Clip the uncertainty envelope to plot bounds."""
    t = data[i]
    right = x + width
    page.card(x, y, right, y+256)
    page.icon(x+31, y+31, "activity", BLUE, 26)
    page.text(x+55, y+31, "Traction (N)", 23, bold=True)
    page.line([(x+226, y+31), (x+254, y+31)], BLUE, 3)
    page.text(x+264, y+31, "Estimate", 18, BLUE, bold=True)
    page.mono(x+362, y+31, f"{t.tension_hat_N:.2f}", 18, BLUE, bold=True)
    page.box(x+446, y+24, x+471, y+38, TINT[GOLD], GOLD, 2)
    page.mono(x+488, y+31, f"± {t.tension_uncertainty_N:.2f}", 18, INK)
    page.line([(x+600, y+31), (x+628, y+31)], INK, 2)
    page.text(x+640, y+31, "True", 18, INK, bold=True)
    page.mono(x+702, y+31, f"{t.traction_N:.2f}", 18, INK, bold=True)
    left, end, top, bottom = x+46, right-123, y+68, y+213

    def px(time):
        return left+(end-left)*(time-data[0].time_s)/duration

    def py(value):
        return bottom-(bottom-top)*value/upper

    for k in np.arange(0, upper + .001, max(1, np.ceil(upper/5))):
        page.dash(left, py(k), end, py(k))
        page.mono(left-13, py(k), f"{k:g}", anchor="rm")
    interval = .5 if duration <= 3 else max(1., np.ceil(duration/8))
    for time in np.arange(0, duration+.001, interval):
        point = px(data[0].time_s+time)
        page.dash(point, top, point, bottom)
        page.mono(point, bottom+20, f"{time:.1f}", anchor="mm")
    page.mono(end+12, bottom+20, "Time (s)", 15)
    # Polygon coordinates extend beyond the axes when the band crosses an axis limit.
    # Use a separate image for clipping, so out-of-range lines never ride a rail.
    plot = page.image.crop((2*left, 2*top, 2*end+1, 2*bottom+1))
    draw = ImageDraw.Draw(plot, "RGBA")
    series = data[:i+1]

    def path(get):
        return [(round((px(s.time_s)-left)*2), round((py(get(s))-top)*2)) for s in series]

    lo = path(lambda s: s.tension_hat_N-s.tension_uncertainty_N)
    hi = path(lambda s: s.tension_hat_N+s.tension_uncertainty_N)
    if i:
        draw.polygon(lo+hi[::-1], GOLD+"33")
        for edge in (lo, hi):
            draw.line(edge, GOLD+"B0", 2)
        draw.line(path(lambda s: s.traction_N), INK, 4, joint="curve")
        draw.line(path(lambda s: s.tension_hat_N), BLUE, 5, joint="curve")
    page.image.paste(plot, (2*left, 2*top))
    page.line([(left, top), (left, bottom), (end, bottom)])
    if limit is not None:
        page.dash(left, py(limit), end, py(limit), RUST, 1.5, 7)
        page.mono(end+12, py(limit), f"F_max {limit:g} N", 15, RUST, bold=True)
    for name, when in t.events:
        flag = {"Slip detected": "Slip", "Hold recovered": "Hold",
                "Blackout": "Blackout", "Compliant unload": "Unload"}.get(name)
        if flag:
            xx = px(when)
            page.dash(xx, top+4, xx, bottom, MUTED, 1, 3)
            page.mono(xx, top-7, flag, 15, INK, anchor="mm")
    if any(a[1] < 0 for a in hi):
        page.text(end+12, top+65, "Band above", 16, MUTED)
        page.text(end+12, top+86, f"{upper:g} N clipped", 16, MUTED)
    xx = px(t.time_s)
    page.line([(xx, top), (xx, bottom)], BLUE, 1)
    for value, color in [(t.traction_N, INK), (t.tension_hat_N, BLUE)]:
        if 0 <= value <= 4:
            page.circle(xx, py(value), 4.5, CARD, color, 1)


def _header(page, act, t):
    page.mono(30, 29, "CLASSIC PSM   /   MUJOCO SIMULATION", 16, BLUE, bold=True)
    page.text(29, 68, "dVRK tissue recovery", 37, bold=True)
    page.line([(465, 21), (465, 87)], RULE)
    name = "WET SLIP" if act == 1 else "TWO-PHASE SAFE PATIENT RELEASE"
    page.mono(498, 29, f"ACT 0{act}   /   {name}", 16, BLUE, bold=True)
    page.text(497, 68, t.status, 28, bold=True)
    _tier(page, t, None, 38, right=1410)
    page.mono(1298, 79, f"{t.speed:.2f}×   /   {t.time_s:.3f} s", 17, INK, anchor="mm")


def _views(page, views, t, fault):
    detail, profile, arm = views
    for x, end, name, glyph, label in [
        (30, 682, "CAM A   /   ENDOSCOPIC DETAIL", "crosshair", f"Jaw  {t.jaw_rad:.3f} rad"),
        (702, 1410, "CAM B   /   OBLIQUE PROFILE", "layers", f"Clearance  {t.clearance_mm:.2f} mm"),
    ]:
        page.card(x, 107, end, 505)
        page.icon(x+29, 130, glyph, BLUE, 22)
        page.mono(x+52, 130, name, 16, INK, bold=True)
        page.mono(end-19, 130, label, 16, BLUE, anchor="rm")

    if detail is None:
        # Never expose the scene through the shutter. Show the outage timer
        # on paper while the independent oblique camera continues recording.
        page.icon(356, 237, "alert", RUST, 44)
        page.text(356, 295, "Endoscope blackout", 32, bold=True, anchor="mm")
        page.text(356, 343, "The controller has lost the RGB edge signal.", 19, MUTED, anchor="mm")
        elapsed = t.time_s - fault.occlusion_start_s
        page.mono(356, 401, f"{elapsed:.3f} s without vision", 19, RUST, anchor="mm")
    else:
        page.paste(detail, 32, 152)
        page.box(51, 171, 221, 211, CARD, INK)
        page.text(136, 190, "Vessel keep-out", 20, role="note", anchor="mm")
        page.line([(136, 211), (136, 246), (208, 281)])
        page.circle(213, 283, 5, INK, CARD)
    page.paste(arm, 1040, 152)
    for x, end in ((30, 682), (702, 1410)):
        page.line([(x, 152), (end, 152)], width=2)
        page.box(x, 107, end, 505, None, width=2)
    # Inset of the same exposure at the working end of the articulated arm.
    mask = Image.new("L", (648, 648))
    ImageDraw.Draw(mask).ellipse((0, 0, 647, 647), fill=255)
    page.image.paste(profile.resize(mask.size, Image.Resampling.BILINEAR), (1434, 332), mask)
    page.circle(879, 328, 162, INK, width=2)
    page.circle(1086, 236, 19, BLUE, width=2)
    page.line([(1015, 240), (1066, 236)], BLUE)
    page.text(1300, 450, "Classic PSM", 22, role="note", anchor="mm")
    page.line([(1228, 450), (1216, 450), (1188, 343)])
    page.circle(1187, 338, 5, INK, CARD)


def _monitor(page, t):
    page.card(952, 523, 1410, 779)
    page.icon(984, 554, "shield", BLUE)
    page.text(1007, 554, "Barrier activity", 23, bold=True)
    for x, name, active in ((975, "Force", t.force_active), (1188, "Vessel", t.vessel_active)):
        accent = BLUE if active else MUTED
        page.box(x, 582, x+199, 618, TINT[BLUE] if active else PAPER, accent, 18)
        page.text(x+18, 600, name, 17, accent, bold=True)
        page.mono(x+180, 600, "ACTIVE" if active else "IDLE", 16, accent, bold=True, anchor="rm")
    for y, label, value in (
        (650, "Force-time product (FTP)", f"{t.force_time_product_Ns:.3f} N·s"),
        (695, "Peak plastic strain", f"{np.max(np.abs(t.plastic_strain)):.3%}"),
        (740, "Tip speed command", f"{t.speed_mm_s:.2f} mm/s"),
    ):
        page.text(976, y, label, 19)
        page.mono(1386, y, value, 21, INK, bold=True, anchor="rm")
        if y != 740:
            page.line([(976, y+22), (1386, y+22)], RULE, 1)


def _page(act, data, i, limit, views):
    from .replay import BLACKOUT, DURATION
    page = Sheet(*MOVIE_SIZE)
    t = data[i]
    _header(page, act, t)
    _views(page, views, t, BLACKOUT)
    _traction(page, data, i, limit, DURATION)
    _monitor(page, t)
    return page.finish()


def render_demo(dest=DEFAULT_VIDEO):
    from .replay import Cameras, FPS, trials
    episodes = trials()
    for data, _ in episodes:
        _validate(data)
    # Show a loaded pinch with a binding barrier visible on the HUD.
    first = episodes[0][0]
    preview = max((i for i, t in enumerate(first) if (t.force_active or t.vessel_active)
                   and min(t.tension_hat_N, t.traction_N) > 0.01),
                  key=lambda i: min(first[i].tension_hat_N, first[i].traction_N))
    print(f"Preview frame {preview} at {first[preview].time_s:.3f} s", flush=True)

    def pages():
        camera = Cameras()
        with camera.renderer:
            for act, (data, limit) in enumerate(episodes, 1):
                for i, t in enumerate(data):
                    yield _page(act, data, i, limit, camera.views(t))

    return _encode(pages(), dest, MOVIE_SIZE, FPS, preview)


def render_split_screen_video(frames: Iterable, telemetry: Iterable[Telemetry | Mapping],
                              out_mp4: str | Path, fps: int = 60) -> Path:
    """Independent single-camera encoder for external data and the Gate 0 replays."""
    data = [Telemetry(**t) if isinstance(t, Mapping) else t for t in telemetry]
    _validate(data)
    # A plastic Gate 0 replay can exceed the closed-loop demo's 4 N scale.
    peak = max(max(t.traction_N, t.tension_hat_N+t.tension_uncertainty_N) for t in data)
    upper = max(4, np.ceil(peak))
    fields = [t.plastic_strain if t.axial_strain is None else t.axial_strain for t in data]
    strain_max = max(.001, max(np.max(np.abs(field)) for field in fields))
    pale, dark = [np.array(ImageColor.getrgb(c)) for c in (CARD, RUST)]

    def pages():
        for i, (frame, t) in enumerate(zip(frames, data, strict=True)):
            page = Sheet(WIDTH, HEIGHT)
            page.card(30, 24, 698, 422)
            page.card(716, 24, 1250, 422)
            view = frame if isinstance(frame, Image.Image) else Image.fromarray(frame)
            camera = ImageOps.contain(view.convert("RGB"), (664, 394))
            if t.tissue_outline_px is not None:
                scale = np.divide(camera.size, view.size)
                points = [tuple(p) for p in np.asarray(t.tissue_outline_px)*scale]
                ImageDraw.Draw(camera).line(points+points[:1], BLUE, 2)
            page.paste(camera, 364-camera.width//2, 223-camera.height//2)
            if t.events:
                name, time = t.events[-1]
                page.box(45, 37, 371, 71)
                page.mono(55, 54, f"{time:.2f} s  {name}", 16, INK)
            if t.cbf_active:
                page.box(485, 37, 684, 71, TINT[BLUE], BLUE)
                page.mono(584, 54, "CBF-QP ACTIVE", 16, BLUE, anchor="mm")
            page.mono(740, 57, t.source, 16, BLUE, bold=True)
            _tier(page, t, 740, 109)
            page.mono(1225, 109, f"{t.time_s:.3f} s", 20, INK, anchor="rm")
            for j, (label, value) in enumerate((
                ("Regime", RegimeEstimate(t.regime).value.replace("_", " ")),
                ("Force margin", f"{t.h_force:.3f} N"),
                ("Strain margin", f"{t.h_strain:.3f}"),
                ("Force-time product", f"{t.force_time_product_Ns:.4f} N·s"),
                ("Peak plastic strain", f"{np.max(np.abs(t.plastic_strain)):.3%}"),
            )):
                page.text(740, 153+32*j, label, 18)
                page.mono(1225, 153+32*j, value, 19, INK, anchor="rm")
            label = "Plastic strain" if t.axial_strain is None else "Absolute axial strain"
            values = np.abs(fields[i])/strain_max
            colors = np.rint(pale+(dark-pale)*values[..., None]).astype(np.uint8)
            heatmap = Image.fromarray(colors).resize((486, 52), Image.Resampling.NEAREST)
            page.paste(heatmap, 740, 312)
            page.box(740, 312, 1226, 364, None, RULE, 0, 1)
            page.text(740, 389, label, 17, MUTED)
            page.mono(1225, 389, f"0 – {strain_max:.2%}", 16, MUTED, anchor="rm")
            _traction(page, data, i, None, data[-1].time_s-data[0].time_s or 1.,
                      y=440, width=1220, upper=upper)
            yield page.finish()

    return _encode(pages(), out_mp4, (WIDTH, HEIGHT), fps)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", "--output", type=Path,
                        help=f"Movie path (sensorless default: {DEFAULT_VIDEO})")
    parser.add_argument("--mode", choices=("elastic", "slip", "plastic", "sensorless"), default="sensorless")
    args = parser.parse_args(argv)
    os.environ.setdefault("MUJOCO_GL", "egl")
    if args.mode == "sensorless":
        render_demo(args.out or DEFAULT_VIDEO)
    else:
        from .gate0 import render_trial
        render_trial(args.mode, args.out or Path("dvrk-demo.mp4"))


if __name__ == "__main__":
    main()
