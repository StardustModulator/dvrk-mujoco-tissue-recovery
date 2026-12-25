"""Render measured Gate 0 states with a common vertical scale and a jaw detail."""
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont

from .sim.arm import equality_counts, require
from .sim.scene import NX, NY, RADIUS
from .sim.trial import STATE

HEIGHT, WIDTH = 672, 864
SPAN, CENTER = .078, .122
PAPER = "#101c2a"
INK = "#eff5fc"
MUTED = "#a9c0cf"
TEAL = "#75e0d4"


def add_geom(sc, kind, size, pos, color):
    g = sc.geoms[sc.ngeom]
    mj.mjv_initGeom(g, kind, np.array(size, float), np.array(pos, float), np.eye(3).ravel(),
                    np.array(color, np.float32))
    sc.ngeom += 1
    return g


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
    cam.azimuth, cam.elevation = (107, -4) if detail else (130, 0)
    hinge = d.xpos[trial.jaws[0], 2]
    gap = trial.mode == "slip" and phase == "hold"
    if detail:
        z, span = (hinge + .0092, .016) if gap else (hinge + .0058, .014)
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
            eye.up[:] = eye.up*np.cos(.68) + np.cross(eye.forward, eye.up)*np.sin(.68)
    # A studio backdrop and short gauge marks at material points. These exist
    # only in the renderer scene, never in collision detection or the dynamics.
    add_geom(sc, mj.mjtGeom.mjGEOM_BOX, [.001, .06, .07] if not detail else [.05, .001, .07],
             [-.019, 0, z] if not detail else [0, .019, z], [.069, .128, .18, 1])
    for j in range(4, NY-1, 4):
        a, b = d.flexvert_xpos[[NY+j, (NX-2)*NY+j]] + [RADIUS, 0, 0]
        mark = add_geom(sc, mj.mjtGeom.mjGEOM_CAPSULE, [.0001]*3, a, [1., .78, .57, 1])
        mj.mjv_connector(mark, mj.mjtGeom.mjGEOM_CAPSULE, .00009, a, b)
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
        for mm in range(-5, 21):
            y = y0 + mm*.001*HEIGHT/SPAN
            tick = 12 if mm % 5 == 0 else 6
            draw.line((x+190, y, x+190+tick, y), fill=MUTED)
            if mm in (0, 10, 20):
                label(draw, (x+209, y), str(mm), 13, MUTED)
        label(draw, (x+190, y0-64), "mm", 14, MUTED)
        y = y0 + sample["extension_mm"]*.001*HEIGHT/SPAN
        draw.line((x+143, y, x+188, y), fill=TEAL, width=2)
        draw.polygon([(x+138, y), (x+146, y+4), (x+146, y-4)], fill=TEAL)
        label(draw, (x+120, 851), f'{sample["extension_mm"]:.2f} mm', 20, TEAL, True, "mm")
    label(draw, (540, 123), "ROTARY JAWS    /    DETAIL", 17, MUTED, True)
    t = trial.samples[detail_phase]["time_s"]
    label(draw, (1404, 123), f"t = {t:.3f} s", 17, MUTED, anchor="rm")
    page.paste(render(renderer, trial, detail_phase, True), (540, top))
    label(draw, (540, 851), "Arrows track the free edge relative to its settled position.", 18, MUTED)
    draw.line((36, 882, 1404, 882), fill="#365061")
    for i, (name, value) in enumerate(stats):
        label(draw, (36+i*352, 915), name.upper(), 16, MUTED, True)
        label(draw, (36+i*352, 958), value, 26, INK, True)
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
                         [("Jaw 1 normal force", f'{1000*p["normal_N"][0]:.1f} mN'),
                          ("Jaw 2 normal force", f'{1000*p["normal_N"][1]:.1f} mN'),
                          ("Sliding friction", f'{p["mu"]:.2f}'),
                          ("Grasp constraints", str(equality_counts(trial.m)["neq_grasp"]))]))
            paths.append(save_frame(renderer, trial, root, "2_elastic_stretch.png", "Elastic springback",
                         [("hold", "UNDER LOAD"), ("relax", "AFTER RELEASE")], "hold",
                         [("Arm retraction", f'{s["hold"]["retraction_mm"]:.2f} mm'),
                          ("Recovered stretch", f'{result["recovered_mm"]:.2f} mm'),
                          ("Plastic strain", f'{result["plastic_max"]:.4f}'),
                          ("Permanent set", f'{result["permanent_set_fraction"]:.4%}')]))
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
