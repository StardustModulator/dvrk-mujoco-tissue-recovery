"""MuJoCo plant, CRTK endpoint and privileged episode evaluation."""
import os
import sys

# Select the headless backend before importing MuJoCo. Respect caller settings.
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from .arm import check_arm, equality_counts, inspect_arm
from .disturbance import PLANT_MODELS, PlantModel, TransmissionDisturbance
from .evaluator import GroundTruthEvaluator
from .faults import FaultInjector
from .runner import DVRKTissueEnv
from .scene import Specimen
from .trial import Trial

__all__ = [
    "DVRKTissueEnv", "FaultInjector", "GroundTruthEvaluator", "PLANT_MODELS", "PlantModel",
    "TransmissionDisturbance",
    "Specimen", "Trial", "check_arm", "equality_counts", "inspect_arm",
]
