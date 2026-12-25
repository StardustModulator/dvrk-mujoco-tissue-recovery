"""Load the same bed, inverted Classic PSM and anchored flap for every trial."""
from dataclasses import dataclass
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from ..assets import SCENE, TISSUE_FAST, tissue_path
from ..crtk import JAW_CLOSE as CLOSE, JAW_OPEN as OPEN

# The fast asset is also the nominal specimen definition for Gate 0.
_flap = ET.parse(TISSUE_FAST).find("worldbody/flexcomp")
_material = _flap.find("elasticity")
NX, NY, _ = map(int, _flap.get("count").split())
DX, DY, _ = map(float, _flap.get("spacing").split())
RADIUS = float(_flap.get("radius"))
THICKNESS = float(_material.get("thickness"))
LENGTH = (NY - 1) * DY
MASS = float(_flap.get("mass"))
YIELD = float(_material.get("yield").split()[0])
YOUNG = float(_material.get("young"))
MU = float(_flap.find("contact").get("friction").split()[0])
START = .12
WET = .2
DROP_AT = .008


@dataclass(frozen=True)
class Specimen:
    normal_m: float = 0.
    lateral_m: float = 0.
    edge_from_hinge_m: float = .006
    young_Pa: float = YOUNG
    mu: float = MU

    @classmethod
    def randomized(cls, seed):
        rng = np.random.default_rng(seed)
        x, y = rng.uniform(-.00012, .00012, 2)
        return cls(x, y, .006 + rng.uniform(-.00018, .00018),
                   YOUNG*rng.uniform(.92, 1.08), rng.uniform(.66, .78))


def build(specimen=Specimen(), tissue_mode="fast"):
    """Override only the include in memory. The nominal runs use unedited MJCF."""
    tissue = tissue_path(tissue_mode)
    content = tissue.read_bytes()
    if specimen != Specimen():
        root = ET.fromstring(content)
        flap = root.find("worldbody/flexcomp")
        z = float(flap.get("pos").split()[2]) + specimen.edge_from_hinge_m - Specimen.edge_from_hinge_m
        flap.set("pos", f"{specimen.normal_m} {specimen.lateral_m} {z}")
        flap.find("elasticity").set("young", str(specimen.young_Pa))
        flap.find("contact").set("friction", f"{specimen.mu} .0001 .00001")
        content = ET.tostring(root)
    return mj.MjModel.from_xml_path(str(SCENE), assets={TISSUE_FAST.name: content})
