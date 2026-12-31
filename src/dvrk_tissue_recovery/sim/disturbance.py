"""Transmission losses and current sensing on the plant side of CRTK.

Yang & Wu, arXiv:2612.35981 report compensated dVRK-Si force RMSE of
1.22–1.46 N. We use this as an error scale for the simulated axial channel.
The individual Classic coefficients below are engineering assumptions.

Two insertion plants share the other seven drives, the breakaway, the drift and
the readout noise:

- "matched" is the v4 plant. Its Coulomb, viscous, Dahl and seal terms have the
  same form as the v4 observer, which makes estimation an inverse crime. It also
  draws from the same stream as `generate_scenarios`. Kept as a reference.
- "mismatched" is the primary v5 plant. Friction is LuGre with a Stribeck curve,
  the seal drag saturates as a power law and depends on direction, and the cable
  has backlash. No observer model contains these terms.
- "mismatched_alt_seal" is the same installation with another seal curve, one
  that keeps rising with speed. Out of distribution only: the observer's frozen
  calibration has never seen it.
"""
from __future__ import annotations

from typing import Literal

import numpy as np

PlantModel = Literal["matched", "mismatched", "mismatched_alt_seal"]
PLANT_MODELS: tuple[PlantModel, ...] = ("matched", "mismatched", "mismatched_alt_seal")
SealCurve = Literal["saturating", "rising"]
SEAL_CURVES: dict[PlantModel, SealCurve] = {
    "mismatched": "saturating", "mismatched_alt_seal": "rising"}
AXIAL = 2
# Independent child stream for the plant. Stream 1 is the camera noise.
PLANT_STREAM = 3


class LuGreInsertion:
    """Bristle friction and seal drag of the insertion shaft, redrawn per seed.

        g(v) = Fc + (Fs - Fc) exp(-(v / vs)^2)
        dz/dt = v - sigma0 |v| z / g(v)
        F = sigma0 z + sigma1 dz/dt + sigma2 v + seal(v)
    """

    # Sliding friction without the seal, equal to the sum of the matched
    # Coulomb and preload terms. Damp the bristles for the nominal moving mass.
    _sliding_N = .83
    _seal_N = .27
    _mass_kg = .22

    def __init__(self, rng: np.random.Generator, dt: float,
                 seal_curve: SealCurve = "saturating") -> None:
        if seal_curve not in SEAL_CURVES.values():
            raise ValueError(f"Unknown seal curve {seal_curve!r}")
        self.dt = dt
        self.seal_curve = seal_curve
        self.sliding_N = self._sliding_N * rng.uniform(.60, 1.50)
        self.static_N = self.sliding_N * rng.uniform(1.2, 1.8)
        self.stribeck_mps = rng.uniform(.001, .006)
        self.stiffness = self.sliding_N / rng.uniform(.00015, .00035)
        self.viscous = 3. * rng.uniform(.65, 1.45)
        self.bristle_damping = max(
            0., 2. * np.sqrt(self.stiffness * self._mass_kg) - self.viscous)
        # Separate lips resist insertion and withdrawal. Both curves make the same
        # draws, so one seed is one installation and only the seal differs.
        self.seal_N = self._seal_N * rng.uniform(.55, 1.55, size=2)
        self.seal_speed_mps = rng.uniform(.002, .010)
        self.seal_power = rng.uniform(1.1, 1.9)
        self.backlash_m = rng.uniform(.00005, .00030)
        self.deflection = 0.
        self.shaft_command: float | None = None

    def seal(self, v: float) -> float:
        """Rises with speed from zero, unlike a drag peaking at low speed.

        The saturating curve is a power law. The alternative grows with the square
        root of speed above a Coulomb step, so it never levels off.
        """
        if self.seal_curve == "rising":
            scale = self.seal_N[int(v > 0.)] / self._seal_N
            return float(scale * (.15 + .24 * np.sqrt(abs(v) / .02)) * np.tanh(v / .003))
        r = (abs(v) / self.seal_speed_mps)**self.seal_power
        return float(np.sign(v) * self.seal_N[int(v > 0.)] * r / (1. + r))

    def load(self, v: float) -> float:
        g = self.sliding_N + (self.static_N - self.sliding_N) * np.exp(-(v / self.stribeck_mps)**2)
        # Exact for constant v over the step, so stiff bristles stay stable.
        steady = np.sign(v) * g / self.stiffness
        decay = np.exp(-self.stiffness * abs(v) * self.dt / g)
        z = steady + (self.deflection - steady) * decay
        rate = (z - self.deflection) / self.dt
        self.deflection = z
        return (self.stiffness * z + self.bristle_damping * rate + self.viscous * v
                + self.seal(v))

    def transmit(self, command: float) -> float:
        """Play operator. The shaft follows only once the cable slack is taken up."""
        half = self.backlash_m / 2
        y = command if self.shaft_command is None else self.shaft_command
        self.shaft_command = min(max(y, command - half), command + half)
        return self.shaft_command


class TransmissionDisturbance:
    """Eight physical drives ordered as in the Classic MJCF (insertion is in m)."""

    # Coulomb limits [N m or N], viscous coefficients and cable preload.
    _coulomb = np.array([.012, .014, .45, .0006, .00045, .00045, 3e-6, 3e-6])
    _viscous = np.array([.035, .04, 3., .0005, .0003, .0003, 2e-6, 2e-6])
    _preload = np.array([.008, .009, .38, .0004, .00025, .00025, 2e-6, 2e-6])
    _takeup = np.array([.002, .002, .00025, .005, .005, .005, .003, .003])
    _current_std = np.array([.008, .009, .89, .00032, .00018, .00018, 1e-5, 1e-5])

    def __init__(self, model, seed: int = 0, *, plant_model: PlantModel = "matched"):
        if plant_model not in PLANT_MODELS:
            raise ValueError(f"Expected plant_model in {PLANT_MODELS}, got {plant_model!r}")
        self.plant_model = plant_model
        self._model = model
        self._drives = model.jnt_dofadr[model.actuator_trnid[:, 0]]
        self._base_frictionloss = model.dof_frictionloss[self._drives].copy()
        self._base_damping = model.dof_damping[self._drives].copy()
        self.dt = model.opt.timestep
        self.reset(seed)

    def reset(self, seed: int) -> None:
        mismatched = self.plant_model != "matched"
        # The v4 stream repeats the first draws of generate_scenarios(seed), so
        # fault severity and friction are coupled there. Never reuse it.
        self._rng = rng = np.random.default_rng([seed, PLANT_STREAM] if mismatched else seed)
        # Each installation starts from the original MJCF, even on replay.
        c_scale = rng.uniform(.60, 1.50)
        v_scale = rng.uniform(.65, 1.45)
        self._model.dof_frictionloss[self._drives] = self._base_frictionloss + self._coulomb * c_scale
        self._model.dof_damping[self._drives] = self._base_damping + self._viscous * v_scale
        self._cable_preload = self._preload * rng.uniform(.65, 1.45)
        self._cable_takeup = self._takeup * rng.uniform(.65, 1.45)
        self._seal_scale = rng.uniform(.55, 1.55)
        self._breakaway_N = rng.choice([-1., 1.]) * rng.uniform(.25, .45)
        self._drift_N = rng.choice([-1., 1.]) * rng.uniform(.20, .40)
        self._loading = np.zeros(8)
        self._elapsed_s = 0.
        self.insertion = None
        if mismatched:
            # One model replaces every matched axial friction term.
            axial = self._drives[AXIAL]
            self._model.dof_frictionloss[axial] = self._base_frictionloss[AXIAL]
            self._model.dof_damping[axial] = self._base_damping[AXIAL]
            self._cable_preload[AXIAL] = self._seal_scale = 0.
            self.insertion = LuGreInsertion(rng, self.dt, SEAL_CURVES[self.plant_model])

    def transmit(self, command: np.ndarray, *, position_mode: bool = True) -> np.ndarray:
        """Shaft-side actuator command. The encoder reads the shaft, not this."""
        if self.insertion is None or not position_mode:
            return command
        shaft = np.array(command, dtype=float)
        shaft[AXIAL] = self.insertion.transmit(shaft[AXIAL])
        return shaft

    def load(self, velocity: np.ndarray) -> np.ndarray:
        """Dahl friction memory traverses the cable take-up on reversal."""
        travel = velocity * self.dt / self._cable_takeup
        self._loading = (self._loading + travel) / (1. + np.abs(travel))
        load = self._cable_preload * self._loading
        # A signed seal offset near rest fades as the shaft breaks free.
        v = velocity[2]
        seal = (.27 + .09 * np.exp(-(v / .008)**2)) * np.tanh(v / .003)
        load[2] += self._seal_scale * seal + self._breakaway_N * np.exp(-(v / .004)**2)
        if self.insertion is not None:
            load[2] += self.insertion.load(v)
        # Smoothly ramp the axial bias on the physics clock, then hold it.
        phase = min(1., self._elapsed_s / 2.6)
        load[2] += self._drift_N * phase**2 * (3. - 2. * phase)
        self._elapsed_s += self.dt
        return load

    def sample(self, actuator_force: np.ndarray) -> np.ndarray:
        """The motor already works against all losses. Add readout noise once."""
        return actuator_force + self._rng.normal(size=8) * self._current_std
