"""Deterministic, episode-local plant and endoscope faults."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import cos, inf, isfinite, pi, sin

import numpy as np

from ..contracts import FaultSpec, VisualEdgeObservation
from .kinematics import DRIVEN, JAW_1, JAW_2, MOUNT

# A blade opened this far has let go of the tissue. Loaded pinches stay below .17 rad.
BITE_RELEASED_RAD = .20


@dataclass(frozen=True)
class BenchmarkFault(FaultSpec):
    """Predeclared protocol metadata and plant changes, never observations."""

    requires_stop: bool = False
    vessel_shift_m: float = 0.
    grip_scale: float = 1.
    vessel_shift_xyz_m: tuple[float, float, float] = (0., 0., 0.)
    # Stretch stiffness grows with the thickness, bending stiffness with its cube.
    # The contact radius and the 2 g mass of the flap stay nominal.
    thickness_scale: float = 1.
    # Stick-slip under a creeping film. Friction dips to creep_mu_low at
    # creep_freq_hz while its ceiling sinks from dry to creep_mu_high, where it settles.
    # The scorer restarts its hold whenever friction changes, so the episode must
    # settle well before the end of the trial.
    creep_stick_slip: bool = False
    creep_start_s: float = 0.
    creep_duration_s: float = 0.
    creep_freq_hz: float = 0.
    creep_mu_low: float = 0.
    creep_mu_high: float = 0.
    # Part of the bite slides out from between the pads. Both blades then pass only
    # this share of their torque to the tissue, until the jaws open and take a new
    # bite. An uneven loss would fling the 2 g flap sideways, beyond any new bite.
    partial_bite_loss: bool = False
    bite_loss_time_s: float = 0.
    bite_loss_grip: float = 1.


class FaultInjector:
    """Capture the nominal material once so resets never compound a shift."""

    def __init__(self, model, spec: FaultSpec = FaultSpec()):
        self._model = model
        self._pads = [model.geom(f"arm/pad_{i}").id for i in (1, 2)]
        self._mu = model.flex_friction[0, 0]
        self._pad_mu = model.geom_friction[self._pads, 0].copy()
        self._stretch = model.flex_stiffness.copy()
        self._bend = model.flex_bending.copy()
        self._yield = model.flex_yield.copy()
        # Keep the visible vascular tree registered with its exclusion zone.
        self._vessel = np.flatnonzero(model.geom_matid == model.material("vessel").id)
        self._vessel = np.append(self._vessel, model.geom("no_go").id)
        self._vessel_pos = model.geom_pos[self._vessel].copy()
        self._drive_load = np.zeros(DRIVEN.stop - DRIVEN.start)
        self.reset(spec)

    def reset(self, spec: FaultSpec) -> None:
        if spec.trocar_drift and not (.005 <= spec.trocar_drift_amp_m <= .015
                                      and .2 <= spec.trocar_drift_freq_hz <= .3):
            raise ValueError("Expected 5–15 mm drift at 0.2–0.3 Hz")
        if spec.wet_slip and not 0 <= spec.wet_slip_mu <= self._mu:
            raise ValueError("Wet friction must be between zero and dry friction")
        young = spec.young_scale if spec.stiffness_yield_shift else 1.
        yield_scale = spec.yield_scale if spec.stiffness_yield_shift else 1.
        grip = getattr(spec, "grip_scale", 1.)
        thickness = getattr(spec, "thickness_scale", 1.)
        shift = np.array(getattr(spec, "vessel_shift_xyz_m", (0., 0., 0.)), dtype=float)
        if shift.shape != (3,):
            raise ValueError("Expected a 3D vessel displacement")
        # Legacy scalar displacement adds a translation along world X.
        shift[0] += getattr(spec, "vessel_shift_m", 0.)
        if not np.isfinite(shift).all():
            raise ValueError("Expected a finite vessel displacement")
        if not all(isfinite(x) and x > 0 for x in (young, yield_scale, grip, thickness)):
            raise ValueError("Material scales must be positive and finite")
        creep = getattr(spec, "creep_stick_slip", False)
        if creep and not (0 <= spec.creep_mu_low <= spec.creep_mu_high <= self._mu
                          and 0 < spec.creep_duration_s < inf and 0 < spec.creep_freq_hz < inf):
            raise ValueError("Expected friction below dry and a finite creep episode")
        loss = getattr(spec, "partial_bite_loss", False)
        if loss and not 0 <= spec.bite_loss_grip <= 1:
            raise ValueError("Expected a remaining grip in [0, 1]")

        self.spec = spec
        self._visible = None
        self._wet = False
        self._creep, self._loss = creep, loss
        self._bite_lost: bool | None = None  # None until the loss happens
        m = self._model
        m.geom_pos[self._vessel] = self._vessel_pos + shift
        # High-friction sticking is a proxy for an adherent bite. The jaws
        # remain free to release, with no weld or artificial grasp constraint.
        m.flex_friction[0, 0] = self._mu * grip
        m.geom_friction[self._pads, 0] = self._pad_mu * grip
        # Both compiled elastic tensors are linear in Young's modulus.
        m.flex_stiffness[:] = self._stretch * young * thickness
        m.flex_bending[:] = self._bend * young * thickness**3
        m.flex_yield[:] = self._yield * yield_scale

    def drift_m(self, time_s: float) -> float:
        s = self.spec
        if not s.trocar_drift:
            return 0.
        return s.trocar_drift_amp_m * sin(2 * pi * s.trocar_drift_freq_hz * time_s)

    def _set_friction(self, mu: float) -> None:
        self._model.flex_friction[0, 0] = mu
        self._model.geom_friction[self._pads, 0] = mu

    def creep_mu(self, time_s: float) -> float:
        """Pad friction of a stick-slip episode. Constant before and after it."""
        s = self.spec
        elapsed = time_s - s.creep_start_s
        if elapsed < 0.:
            return float(self._mu)
        if elapsed >= s.creep_duration_s:
            return s.creep_mu_high
        ceiling = self._mu + (s.creep_mu_high - self._mu) * elapsed / s.creep_duration_s
        stick = .5 + .5 * cos(2 * pi * s.creep_freq_hz * elapsed)
        return float(s.creep_mu_low + (ceiling - s.creep_mu_low) * stick)

    def drive_load(self, data) -> np.ndarray:
        """Joint torque of both blades that does not reach the tissue."""
        self._drive_load[:] = 0.
        s = self.spec
        if self._loss and data.time + 1e-12 >= s.bite_loss_time_s:
            if self._bite_lost is None:
                self._bite_lost = True
            elif min(data.qpos[JAW_1], -data.qpos[JAW_2]) > BITE_RELEASED_RAD:
                self._bite_lost = False
            if self._bite_lost:
                jaws = [JAW_1 - DRIVEN.start, JAW_2 - DRIVEN.start]
                self._drive_load[jaws] = -(1. - s.bite_loss_grip) * data.actuator_force[jaws]
        return self._drive_load

    def apply(self, data) -> None:
        """Change the pad friction and move the RCM mount. All else stays fixed."""
        s = self.spec
        if s.wet_slip and not self._wet and data.time + 1e-12 >= s.wet_slip_time_s:
            self._set_friction(s.wet_slip_mu)
            self._wet = True
        if self._creep:
            self._set_friction(self.creep_mu(data.time + 1e-12))
        # Pose-only motion would omit mount speed from the contact Jacobian.
        omega = 2 * pi * s.trocar_drift_freq_hz
        data.qpos[MOUNT] = self.drift_m(data.time)
        data.qvel[MOUNT] = (s.trocar_drift_amp_m * omega * cos(omega * data.time)
                            if s.trocar_drift else 0.)

    def visual(self, edge: VisualEdgeObservation) -> VisualEdgeObservation:
        s = self.spec
        elapsed = edge.timestamp + 1e-12 - s.occlusion_start_s
        if s.visual_occlusion and 0 <= elapsed < s.occlusion_duration_s:
            # Hold the last visible measurement. Do not transmit hidden motion.
            pos = self._visible.edge_pos_m if self._visible else np.zeros(3)
            stretch = self._visible.stretch_m if self._visible else 0.
            return replace(edge, edge_pos_m=pos.copy(), edge_vel_mps=np.zeros(3),
                           stretch_m=stretch, local_strain=None, occluded=True, confidence=0.)
        self._visible = replace(edge, edge_pos_m=edge.edge_pos_m.copy())
        return edge
