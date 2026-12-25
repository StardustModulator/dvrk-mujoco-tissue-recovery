"""MuJoCo plant, CRTK endpoint and privileged episode evaluation."""
import os
import sys

# Select the headless backend before importing MuJoCo. Respect caller settings.
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from .disturbance import TransmissionDisturbance
from .evaluator import GroundTruthEvaluator
from .faults import FaultInjector
from .runner import DVRKTissueEnv

__all__ = ["DVRKTissueEnv", "FaultInjector", "GroundTruthEvaluator", "TransmissionDisturbance"]
