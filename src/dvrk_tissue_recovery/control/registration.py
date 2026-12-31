"""Where the controller believes the vessel is, and how far to stay away from it.

Every mode moves the same exclusion capsule and sets the same QP reserve. They
differ only in the source of the pose and in the width of the reserve.
"""
from __future__ import annotations

from math import isfinite
from typing import Literal

import numpy as np

from ..contracts import CRTKObservation
from .cbf_qp import CapsuleFixture, RobustISSfCBFQP

RegistrationMode = Literal["v4_fixed", "always_wide_margin", "rgb_online", "oracle_pose"]
REGISTRATION_MODES: tuple[RegistrationMode, ...] = (
    "v4_fixed", "always_wide_margin", "rgb_online", "oracle_pose")

# The pre-operative plan of the exclusion zone.
NOMINAL_CENTER_M = (-.0036, 0., .1124)
HALF_LENGTH_M = .021
NOGO_RADIUS_M = .0043
# Covers servo lag and tip tracking when the pose is right.
NOMINAL_RESERVE_M = .00050
# Nominal reserve plus the largest registration error it is meant to cover.
WIDE_RESERVE_M = .0020 + NOMINAL_RESERVE_M
# Online reserve: nominal plus two standard deviations, up to this limit.
RESERVE_STD_GAIN = 2.
MAX_ONLINE_RESERVE_M = .0020


def vessel_fixture(center_m=NOMINAL_CENTER_M) -> CapsuleFixture:
    x, y, z = center_m
    return CapsuleFixture([x, y - HALF_LENGTH_M, z], [x, y + HALF_LENGTH_M, z], NOGO_RADIUS_M)


def online_reserve_m(std_m: float) -> float:
    """Widen with the uncertainty of the pose, which also grows as confidence falls."""
    return min(MAX_ONLINE_RESERVE_M, NOMINAL_RESERVE_M + RESERVE_STD_GAIN * std_m)


class VesselRegistration:
    """Update one QP's vessel row before each solve."""

    def __init__(self, qp: RobustISSfCBFQP, mode: RegistrationMode = "v4_fixed") -> None:
        if mode not in REGISTRATION_MODES:
            raise ValueError(f"Expected registration_mode in {REGISTRATION_MODES}, got {mode!r}")
        self.qp, self.mode = qp, mode
        self.reset()

    def reset(self) -> None:
        self._place(NOMINAL_CENTER_M, WIDE_RESERVE_M if self.mode == "always_wide_margin"
                    else MAX_ONLINE_RESERVE_M if self.mode == "rgb_online" else NOMINAL_RESERVE_M)

    def _place(self, center_m, reserve_m: float) -> None:
        self.qp.fixtures = (vessel_fixture(center_m),)
        self.qp.nogo_reserve_m = reserve_m

    def update(self, obs: CRTKObservation) -> None:
        """The two fixed modes ignore every vessel field of the observation."""
        if self.mode == "rgb_online":
            seen = obs.vessel
            if seen is None:
                raise ValueError("rgb_online needs an endoscopic vessel registration")
            if not (np.isfinite(seen.center_m).all() and 0. <= seen.std_m and isfinite(seen.std_m)):
                # Keep the last pose behind the widest margin.
                self.qp.nogo_reserve_m = MAX_ONLINE_RESERVE_M
                return
            self._place(seen.center_m, online_reserve_m(seen.std_m))
        elif self.mode == "oracle_pose":
            if obs.oracle_vessel_center_m is None:
                raise ValueError("oracle_pose needs an instrumented observation")
            self._place(obs.oracle_vessel_center_m, NOMINAL_RESERVE_M)
