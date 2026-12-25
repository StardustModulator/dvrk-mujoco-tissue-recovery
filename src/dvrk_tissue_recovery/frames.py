"""Render measured Gate 0 states with a common vertical scale and a jaw detail."""
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont

from .sim.arm import require
from .sim.trial import STATE

HEIGHT, WIDTH = 672, 864
SPAN, CENTER = .080, .122
PAPER = "#101c2a"
INK = "#eff5fc"
MUTED = "#a9c0cf"
TEAL = "#75e0d4"


def render(renderer, trial, phase, detail=False):
    m = trial.m
    d = mj.MjData(m)
    mj.mj_setState(m, d, trial.frames[phase], STATE)
    m.flex_friction[0, 0] = trial.samples[phase]["mu"]
    mj.mj_forward(m, d)
    opt = mj.MjvOption()
    opt.sitegroup[:] = 0
    opt.geomgroup[3] = 0
    cam = mj.MjvCamera()
    cam.orthographic = True
    cam.distance = .1
    cam.azimuth, cam.elevation = (121, -4) if detail else (150, 0)
    hinge = d.xpos[trial.jaws[0], 2]
    gap = trial.mode == "slip" and phase == "hold"
    if detail:
        z, span = (hinge + .011, .027) if gap else (hinge + .0058, .020)
    else:
        z, span = CENTER, SPAN
    cam.lookat[:] = [0, 0, z]
    renderer.update_scene(d, camera=cam, scene_option=opt)
    sc = renderer.scene
    for eye in sc.camera:
        eye.frustum_top, eye.frustum_bottom = span/2, -span/2
        eye.frustum_far = .115
        eye.pos[:] = cam.lookat - .055*eye.forward
        if detail:
            eye.up[:] = eye.up*np.cos(.36) + np.cross(eye.forward, eye.up)*np.sin(.36)
    rgb = renderer.render()
    require(rgb.shape == (HEIGHT, WIDTH, 3) and rgb.std() > 5, "Empty offscreen render")
    return Image.fromarray(rgb)


def label(draw, xy, value, size, color=INK, bold=False, anchor="lm"):
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    except OSError:
        font = ImageFont.load_default(size=size)
    draw.text(xy, value, font=font, fill=color, anchor=anchor)


def save_frame(renderer, trial, root, filename, title, comparisons, detail_phase, stats):
    page = Image.new("RGB", (1440, 1000), PAPER)
    draw = ImageDraw.Draw(page)
    label(draw, (36, 47), f"0{filename[0]}    {title}", 35, bold=True)
    label(draw, (1404, 47), "dVRK   /   CLASSIC PSM     +     FLEX 2D", 19, TEAL, True, "rm")
    draw.line((36, 93, 1404, 93), fill="#365061")
    top = 151
    for i, (phase, caption) in enumerate(comparisons):
        x = 36 + i*252
        sample = trial.samples[phase]
        label(draw, (x+120, 123), caption, 17, MUTED, True, "mm")
        view = render(renderer, trial, phase)
        page.paste(view.crop((WIDTH//2-120, 0, WIDTH//2+120, HEIGHT)), (x, top))
        # Tick ruler measures displacement down from the settled lower edge.
        y0 = top + HEIGHT*(.5 + (CENTER-trial.rest)/SPAN)
        draw.rounded_rectangle((x+186, y0-80, x+234, y0+.020*HEIGHT/SPAN+16),
                               radius=6, fill=PAPER)
        for mm in range(-5, 21):
            y = y0 + mm*.001*HEIGHT/SPAN
            tick = 12 if mm % 5 == 0 else 6
            draw.line((x+190, y, x+190+tick, y), fill=MUTED)
            if mm in (0, 10, 20):
                label(draw, (x+209, y), str(mm), 13, MUTED)
        label(draw, (x+190, y0-64), "mm", 14, MUTED)
        y = y0 + sample["extension_mm"]*.001*HEIGHT/SPAN
        draw.line((x+143, y, x+188, y), fill=PAPER, width=3)
        draw.polygon([(x+138, y), (x+146, y+4), (x+146, y-4)], fill=PAPER)
        label(draw, (x+120, 851), f'{sample["extension_mm"]:z.2f} mm', 20, TEAL, True, "mm")
    label(draw, (540, 123), "ROTARY JAWS    /    DETAIL", 17, MUTED, True)
    t = trial.samples[detail_phase]["time_s"]
    label(draw, (1404, 123), f"t = {t:.3f} s", 17, MUTED, anchor="rm")
    page.paste(render(renderer, trial, detail_phase, True), (540, top))
    label(draw, (540, 851), "Arrows track the center of the free edge from its settled position.", 18, MUTED)
    draw.line((36, 882, 1404, 882), fill="#365061")
    for i, (name, value) in enumerate(stats):
        label(draw, (36+i*352, 915), name.upper(), 16, MUTED, True)
        label(draw, (36+i*352, 958), value, 26, INK, True)
    return save_png(page, root, filename)


def save_png(page, root, filename):
    path = root / "gate0_frames" / filename
    path.parent.mkdir(exist_ok=True)
    page.save(path)
    with Image.open(path) as check:
        check.verify()
    return str(path.relative_to(root))


def proof(trial, result, root):
    paths = []
    with mj.Renderer(trial.m, height=HEIGHT, width=WIDTH) as renderer:
        s = result["samples"]
        if trial.mode == "elastic":
            p = s["pinch"]
            paths.append(save_frame(renderer, trial, root, "1_pinch.png", "Friction pinch",
                         [("settle", "OPEN"), ("pinch", "PINCHED")], "pinch",
                         [("Jaw 1 normal force", f'{p["normal_N"][0]:.3f} N'),
                          ("Jaw 2 normal force", f'{p["normal_N"][1]:.3f} N'),
                          ("Sliding friction", f'{p["mu"]:.2f}'),
                          ("Grasp constraints", str(result["equalities"]["neq_grasp"]))]))
            paths.append(save_frame(renderer, trial, root, "2_elastic_stretch.png", "Elastic springback",
                         [("hold", "UNDER LOAD"), ("relax", "AFTER RELEASE")], "hold",
                         [("Arm retraction", f'{s["hold"]["retraction_mm"]:.2f} mm'),
                          ("Recovered stretch", f'{result["recovered_mm"]:.2f} mm'),
                          ("Hold traction", f'{result["hold_traction_N"]:.3f} N'),
                          ("Min. vessel clearance", f'{result["min_clearance_mm"]:.3f} mm')]))
        elif trial.mode == "slip":
            paths.append(save_frame(renderer, trial, root, "3_slip.png", "Wet slip",
                         [("before_drop", "BEFORE DROP"), ("hold", "SLIPPED FREE")], "hold",
                         [("Sliding friction", f'{trial.specimen.mu:.2f}  →  {result["observed_wet_mu"]:.2f}'),
                          ("Slide in contact", f'{result["sliding_to_last_contact_mm"]:.2f} mm'),
                          ("Total relative travel", f'{result["slip_mm"]:.2f} mm'),
                          ("Contacts left", str(sum(s["hold"]["contacts"])))]))
        else:
            paths.append(save_frame(renderer, trial, root, "4_plastic_yield.png", "Plastic yield",
                         [("hold", "UNDER LOAD"), ("relax", "AFTER RELEASE")], "hold",
                         [("Arm retraction", f'{s["hold"]["retraction_mm"]:.2f} mm'),
                          ("Residual stretch", f'{result["residual_mm"]:.2f} mm'),
                          ("Peak plastic strain", f'{result["plastic_max"]:.4f}'),
                          ("Permanent set", f'{result["permanent_set_fraction"]:.1%}')]))
    return paths


def steering(env, results, root):
    """Show the final filtered hold and the clearance on both matched paths."""
    page = Image.new("RGB", (1440, 1000), PAPER)
    draw = ImageDraw.Draw(page)
    label(draw, (36, 47), "05    Vessel clearance", 35, bold=True)
    label(draw, (1404, 47), "dVRK   /   CLASSIC PSM     +     FLEX 2D", 19, TEAL, True, "rm")
    draw.line((36, 93, 1404, 93), fill="#365061")
    options = mj.MjvOption()
    options.sitegroup[:] = 0
    options.geomgroup[3] = 0
    with mj.Renderer(env.model, width=672, height=500) as renderer:
        for x, camera, title in ((36, "arm_overview", "CLASSIC PSM"),
                                 (732, "endoscope", "ENDOSCOPE    /    CBF HOLD")):
            renderer.update_scene(env.data, camera=camera, scene_option=options)
            rgb = renderer.render()
            require(rgb.std() > 5, f"Empty {camera} view")
            label(draw, (x, 123), title, 17, MUTED, True)
            page.paste(Image.fromarray(rgb), (x, 151))

    label(draw, (36, 692), "Tip clearance (mm)", 21, bold=True)
    for mm in range(-1, 6):
        y = 893 - mm*31
        draw.line((76, y, 1404, y), fill=MUTED if mm == 0 else "#294355")
        label(draw, (60, y), str(mm), 15, MUTED, anchor="rm")
    for i in range(0, 131, 20):
        x = 76 + i*1328/130
        label(draw, (x, 951), f"{i/100:.1f}", 16, MUTED, anchor="mm")
    label(draw, (1404, 978), "Time (s)", 16, MUTED, anchor="rm")
    for key, title, color, x in (("straight", "Straight", "#ffab8e", 735),
                                 ("cbf", "CBF", TEAL, 1090)):
        record = results[key]
        label(draw, (x, 692), f'{title} minimum    {record["min_clearance_mm"]:+.3f} mm',
              19, color, True)
        points = [(76 + i*1328/130, 893 - mm*31) for i, mm in enumerate(record["clearance_mm_100hz"], 1)]
        draw.line(points, fill=color, width=4, joint="curve")
    return save_png(page, root, "5_vessel_clearance.png")
