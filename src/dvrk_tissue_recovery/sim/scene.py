"""A hanging, edge-clamped tensile specimen and an inverted Classic PSM."""
from dataclasses import dataclass
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from ..assets import PSM_CLASSIC
from ..crtk import JAW_CLOSE as CLOSE, JAW_OPEN as OPEN

NX, NY = 5, 21
DX, DY = .00077, .0018
RADIUS = .00037
THICKNESS = 2*RADIUS
LENGTH = (NY-1)*DY
MASS = 1000 * THICKNESS * LENGTH * (NX-1)*DX
YIELD = .4
START = .12
WET = .2
DROP_AT = .005


@dataclass(frozen=True)
class Specimen:
    normal_m: float = 0.
    lateral_m: float = 0.
    edge_from_hinge_m: float = .006
    young_Pa: float = 30000.
    mu: float = .72

    @classmethod
    def randomized(cls, seed):
        rng = np.random.default_rng(seed)
        x, y = rng.uniform(-.00012, .00012, 2)
        return cls(x, y, .006 + rng.uniform(-.00018, .00018),
                   30000*rng.uniform(.92, 1.08), rng.uniform(.66, .78))


def build(specimen):
    root = ET.parse(PSM_CLASSIC).getroot()
    root.find("compiler").set("meshdir", str(PSM_CLASSIC.parent / "meshes"))
    world = root.find("worldbody")
    # Rotate the whole robot, including the base. The RCM remains at the origin.
    arm = ET.Element("frame", quat="0 1 0 0")
    arm.extend(world)
    world.clear()
    world.append(arm)
    # Zero wrist angles: 431.8 mm proximal offset, 416.2 mm tool, 9.1 mm wrist.
    hinge = START - .4318 + .4162 + .0091
    bottom = hinge + specimen.edge_from_hinge_m
    x, y = specimen.normal_m, specimen.lateral_m
    sheet = ET.SubElement(world, "flexcomp", name="tissue", type="grid", dim="2",
                          count=f"{NX} {NY} 1", spacing=f"{DX} {DY} .002",
                          pos=f"{x} {y} {bottom+LENGTH/2}", quat=".5 .5 .5 .5",
                          radius=str(RADIUS), mass=str(MASS), rgba=".88 .305 .26 1")
    ET.SubElement(sheet, "contact", contype="2", conaffinity="2", selfcollide="none",
                  priority="1", friction=f"{specimen.mu} .0001 .00001",
                  solimp=".99 .999 .0001", solref=".001 1")
    ET.SubElement(sheet, "elasticity", young=str(specimen.young_Pa), poisson=".3",
                  thickness=str(THICKNESS), damping=".005", elastic2d="both",
                  attrib={"yield": f"{YIELD} 0"})
    ET.SubElement(sheet, "pin", grid=" ".join(f"{i} {NY-1}" for i in range(NX)))
    # Fixed support at the pinned row. No contacts, moving anchors or applied forces.
    ET.SubElement(world, "geom", type="box", pos=f"{x} {y} {bottom+LENGTH+.001}",
                  size=".0018 .006 .001", rgba=".23 .39 .47 1", group="2",
                  contype="0", conaffinity="0")
    ET.SubElement(root.find("visual"), "headlight", ambient=".18 .18 .20",
                  diffuse=".28 .28 .30", specular=".16 .17 .2")
    ET.SubElement(world, "light", type="directional", pos=".1 -.1 .2", dir="-.85 .65 -.6",
                  diffuse=".67 .6 .55", specular=".6 .55 .5", castshadow="false")
    ET.SubElement(world, "light", type="directional", pos="-.1 -.1 .15", dir=".9 .3 -.15",
                  diffuse=".24 .34 .45", specular=".4 .5 .65", castshadow="false")
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
