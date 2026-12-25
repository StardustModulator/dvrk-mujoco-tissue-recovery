"""Render measured Gate 0 states with a common vertical scale and a jaw detail."""
import numpy as np
import mujoco as mj
from PIL import Image

from .bench.ink import BLUE, CARD, GRID, INK, KEEP_OUT_RGBA, MUTED, RULE, RUST, Sheet
from .sim.arm import require
from .sim.trial import STATE

HEIGHT, WIDTH = 672, 864
SPAN, CENTER = .080, .122


def _style_keep_out(scene, model):
    """Recolor only the display copy, leaving the RGB sensor unchanged."""
    zone = model.geom("no_go").id
    for geom in scene.geoms[:scene.ngeom]:
        if geom.objtype == mj.mjtObj.mjOBJ_GEOM and geom.objid == zone:
            geom.rgba[:] = KEEP_OUT_RGBA
            break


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
    _style_keep_out(sc, m)
    for eye in sc.camera:
        eye.frustum_top, eye.frustum_bottom = span/2, -span/2
        eye.frustum_far = .115
        eye.pos[:] = cam.lookat - .055*eye.forward
        if detail:
            eye.up[:] = eye.up*np.cos(.36) + np.cross(eye.forward, eye.up)*np.sin(.36)
    rgb = renderer.render()
    require(rgb.shape == (HEIGHT, WIDTH, 3) and rgb.std() > 5, "Empty offscreen render")
    return Image.fromarray(rgb)


def _plate(number, title):
    page = Sheet(1440, 1000)
    page.mono(36, 47, f"{number:02}", 31, BLUE, bold=True)
    page.text(106, 47, title, 35, bold=True)
    page.mono(1404, 47, "dVRK   /   CLASSIC PSM     +     FLEX 2D", 19, BLUE, bold=True, anchor="rm")
    page.line([(36, 93), (1404, 93)], RULE)
    return page


def _viewport(page, view, x, top):
    page.paste(view, x, top)
    page.box(x, top, x+view.width, top+view.height, None, INK, 0, 2)


def save_frame(renderer, trial, root, filename, title, comparisons, detail_phase, stats):
    page = _plate(int(filename[0]), title)
    top = 151
    for i, (phase, caption) in enumerate(comparisons):
        x = 36 + i*252
        sample = trial.samples[phase]
        page.mono(x+120, 123, caption, 17, MUTED, bold=True, anchor="mm")
        view = render(renderer, trial, phase)
        _viewport(page, view.crop((WIDTH//2-120, 0, WIDTH//2+120, HEIGHT)), x, top)
        # Tick ruler measures displacement down from the settled lower edge.
        y0 = top + HEIGHT*(.5 + (CENTER-trial.rest)/SPAN)
        page.box(x+186, y0-80, x+234, y0+.020*HEIGHT/SPAN+16)
        for mm in range(-5, 21):
            y = y0 + mm*.001*HEIGHT/SPAN
            tick = 12 if mm % 5 == 0 else 6
            page.line([(x+190, y), (x+190+tick, y)], MUTED)
            if mm in (0, 10, 20):
                page.mono(x+209, y, str(mm), 15)
        page.mono(x+210, y0-64, "mm", 15, anchor="mm")
        y = y0 + sample["extension_mm"]*.001*HEIGHT/SPAN
        page.line([(x+138, y), (x+186, y)], width=2)
        page.line([(x+146, y-4), (x+138, y), (x+146, y+4)], width=2)
        page.mono(x+120, 851, f'{sample["extension_mm"]:z.2f} mm', 20, BLUE, bold=True, anchor="mm")
    page.mono(540, 123, "ROTARY JAWS    /    DETAIL", 17, MUTED, bold=True)
    t = trial.samples[detail_phase]["time_s"]
    page.mono(1404, 123, f"t = {t:.3f} s", 17, MUTED, anchor="rm")
    _viewport(page, render(renderer, trial, detail_phase, True), 540, top)
    page.text(540, 851, "Arrows track the center of the free edge from its settled position.", 18, MUTED)
    page.line([(36, 882), (1404, 882)], RULE)
    for i, (name, value) in enumerate(stats):
        page.text(36+i*352, 915, name.upper(), 16, MUTED, bold=True)
        page.mono(36+i*352, 958, value, 26, INK, bold=True)
    return save_png(page.finish(), root, filename)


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
    page = _plate(5, "Vessel clearance")
    options = mj.MjvOption()
    options.sitegroup[:] = 0
    options.geomgroup[3] = 0
    with mj.Renderer(env.model, width=672, height=500) as renderer:
        for x, camera, title in ((36, "arm_overview", "CLASSIC PSM"),
                                 (732, "endoscope", "ENDOSCOPE    /    CBF HOLD")):
            renderer.update_scene(env.data, camera=camera, scene_option=options)
            _style_keep_out(renderer.scene, env.model)
            rgb = renderer.render()
            require(rgb.std() > 5, f"Empty {camera} view")
            page.mono(x, 123, title, 17, MUTED, bold=True)
            _viewport(page, Image.fromarray(rgb), x, 151)

    page.text(36, 692, "Tip clearance (mm)", 21, bold=True)
    page.box(76, 738, 1404, 924, CARD, None, 0)
    for mm in range(-1, 6):
        y = 893 - mm*31
        page.dash(76, y, 1404, y, RULE if mm == 0 else GRID, 1.5 if mm == 0 else 1)
        page.mono(60, y, str(mm), 15, anchor="rm")
    for i in range(0, 131, 20):
        x = 76 + i*1328/130
        page.dash(x, 738, x, 924)
        page.mono(x, 951, f"{i/100:.1f}", anchor="mm")
    page.line([(76, 738), (76, 924), (1404, 924)])
    page.mono(1404, 978, "Time (s)", anchor="rm")
    for key, title, color, x in (("straight", "Straight", RUST, 680), ("cbf", "CBF", BLUE, 1090)):
        record = results[key]
        page.mono(x, 692, f'{title} minimum  {record["min_clearance_mm"]:+.3f} mm',
                  19, color, bold=True)
        points = [(76 + i*1328/130, 893 - mm*31) for i, mm in enumerate(record["clearance_mm_100hz"], 1)]
        page.line(points, color, 2)
    return save_png(page.finish(), root, "5_vessel_clearance.png")
