"""Drafting-paper primitives shared by the demo and benchmark plates."""
from functools import lru_cache
from math import cos, hypot, pi, sin
import subprocess

from PIL import Image, ImageColor, ImageDraw, ImageFont

PAPER, CARD, GRID = "#F6F2E9", "#FCF9F2", "#E6DFD0"
INK, MUTED, RULE = "#1C1B19", "#5C584F", "#CFC7B6"
BLUE, RUST, GREEN, GOLD = "#24557A", "#C4532F", "#2E6F52", "#B57C1E"
KEEP_OUT_RGBA = tuple(v / 255 for v in ImageColor.getrgb(BLUE)) + (.42,)
TINT = {BLUE: "#E3EEF5", RUST: "#F9E4DC", GREEN: "#E6F1EB", GOLD: "#F8EED8"}
FAMILIES = {
    "ui": ("Anthropic Sans", "Instrument Sans", "Plus Jakarta Sans", "Inter"),
    "mono": ("JetBrains Mono", "IBM Plex Mono"),
    "note": ("Architects Daughter", "Patrick Hand"),
}


@lru_cache
def _face(role, bold):
    for family in FAMILIES[role]:
        try:
            name, _, path = subprocess.check_output(
                ["fc-match", "-f", "%{family}|%{file}", family + (":bold" if bold else "")],
                text=True).partition("|")
        except (FileNotFoundError, subprocess.CalledProcessError):
            break
        if family in name.split(",") and path:
            return path
    # Minimal CI images have only DejaVu.
    return "DejaVuSans" + ("Mono" if role == "mono" else "") + ("-Bold" if bold else "") + ".ttf"


@lru_cache(maxsize=128)
def _font(role, size, bold):
    face = ImageFont.truetype(_face(role, bold), size)
    try:
        axes = face.get_variation_axes()
    except OSError:  # static face
        return face
    face.set_variation_by_axes([
        min(axis["maximum"], 700 if bold else 500) if axis["name"] == b"Weight"
        else axis["default"] for axis in axes])
    return face


class Sheet:
    """Coordinates and stroke widths are in output pixels. Draw at double resolution."""
    def __init__(self, width, height):
        self.size = (width, height)
        self.image = Image.new("RGB", (2 * width, 2 * height), PAPER)
        self.draw = ImageDraw.Draw(self.image)
        for x in range(0, width, 22):
            self.line([(x, 0), (x, height)], GRID, .5)
        for y in range(0, height, 22):
            self.line([(0, y), (width, y)], GRID, .5)

    def finish(self):
        return self.image.resize(self.size, Image.Resampling.LANCZOS)

    def text(self, x, y, value, size=17, color=INK, *, bold=False, role="ui", anchor="lm"):
        self.draw.text((2*x, 2*y), value, color, font=_font(role, 2*size, bold), anchor=anchor)

    def mono(self, x, y, value, size=16, color=MUTED, **kwargs):
        self.text(x, y, value, size, color, role="mono", **kwargs)

    def mono_width(self, value, size=16, *, bold=False):
        return _font("mono", 2*size, bold).getlength(value) / 2

    def line(self, points, color=INK, width=1.5):
        self.draw.line([(round(x*2), round(y*2)) for x, y in points],
                       color, round(width*2), joint="curve")

    def dash(self, x, y, end_x, end_y, color=GRID, width=1, dash=5):
        dx, dy = end_x - x, end_y - y
        length = hypot(dx, dy)
        for i in range(0, int(length), 2*dash):
            self.line([(x+dx*f, y+dy*f) for f in (i/length, min(1, (i+dash)/length))],
                      color, width)

    def box(self, x, y, right, bottom, fill=CARD, border=INK, radius=6, width=1.5):
        self.draw.rounded_rectangle((2*x, 2*y, 2*right, 2*bottom), 2*radius,
                                    fill, border, round(width*2))

    def card(self, x, y, right, bottom):
        self.box(x+3, y+3, right+3, bottom+3, "#D8D0BF", None)
        self.box(x, y, right, bottom, width=2)

    def circle(self, x, y, radius, color=INK, fill=None, width=1.5):
        self.draw.ellipse((2*(x-radius), 2*(y-radius), 2*(x+radius), 2*(y+radius)),
                          fill, color, round(2*width))

    def paste(self, image, x, y):
        self.image.paste(image.resize((image.width*2, image.height*2), Image.Resampling.BILINEAR),
                         (2*x, 2*y))

    def icon(self, x, y, name, color=INK, size=24):
        """Round-ended geometric strokes on a 24-unit grid, centered at x, y."""
        unit = size / 24

        def stroke(*path):
            pts = [(x+(a-12)*unit, y+(b-12)*unit) for a, b in path]
            self.line(pts, color)
            for a, b in pts:
                self.circle(a, b, .65, color, color)

        if name == "shield":
            stroke((12, 2), (20, 5), (20, 12), (19, 15.5), (16, 19), (12, 22),
                   (8, 19), (5, 15.5), (4, 12), (4, 5), (12, 2))
        elif name == "activity":
            stroke((2, 12), (6, 12), (9.5, 3), (14.5, 21), (18, 12), (22, 12))
        elif name == "crosshair":
            self.circle(x, y, 9*unit, color)
            for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                stroke((12+dx*6, 12+dy*6), (12+dx*11, 12+dy*11))
        elif name == "lock":
            self.box(x-8*unit, y-2*unit, x+8*unit, y+9*unit, None, color, 2)
            stroke((7, 10), *((12-5*cos(t*pi/16), 7-5*sin(t*pi/16)) for t in range(17)),
                   (17, 10))
            stroke((12, 14), (12, 17))
        elif name == "alert":
            stroke((11, 3), (13, 3), (22, 19), (21, 21), (3, 21), (2, 19), (11, 3))
            stroke((12, 9), (12, 13))
            self.circle(x, y+5*unit, 1, color, color)
        elif name == "layers":
            stroke((2, 7), (12, 2), (22, 7), (12, 12), (2, 7))
            for h in (12, 17):
                stroke((2, h), (12, h+5), (22, h))
        else:
            raise ValueError(f"Unknown glyph {name}")
