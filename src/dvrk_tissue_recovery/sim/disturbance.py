"""Transmission losses and current sensing on the plant side of CRTK.

Yang & Wu, arXiv:2612.35981 report compensated dVRK-Si force RMSE of
1.22–1.46 N. We use this as an error scale for the simulated axial channel.
The individual Classic coefficients below are engineering assumptions.
"""
from __future__ import annotations

import numpy as np


class TransmissionDisturbance:
    """Eight physical drives ordered as in the Classic MJCF (insertion is in m)."""

    # Coulomb limits [N m or N], viscous coefficients and cable preload.
    _coulomb = np.array([.012, .014, .45, .0006, .00045, .00045, 3e-6, 3e-6])
    _viscous = np.array([.035, .04, 3., .0005, .0003, .0003, 2e-6, 2e-6])
    _preload = np.array([.008, .009, .38, .0004, .00025, .00025, 2e-6, 2e-6])
    _takeup = np.array([.002, .002, .00025, .005, .005, .005, .003, .003])
    _current_std = np.array([.008, .009, .89, .00032, .00018, .00018, 1e-5, 1e-5])

    def __init__(self, model, seed: int = 0):
        self._model = model
        self._drives = model.jnt_dofadr[model.actuator_trnid[:, 0]]
        self._base_frictionloss = model.dof_frictionloss[self._drives].copy()
        self._base_damping = model.dof_damping[self._drives].copy()
        self.dt = model.opt.timestep
        self.reset(seed)

    def reset(self, seed: int) -> None:
        self._rng = rng = np.random.default_rng(seed)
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

    def load(self, velocity: np.ndarray) -> np.ndarray:
        """Dahl friction memory traverses the cable take-up on reversal."""
        travel = velocity * self.dt / self._cable_takeup
        self._loading = (self._loading + travel) / (1. + np.abs(travel))
        load = self._cable_preload * self._loading
        # A signed seal offset near rest fades as the shaft breaks free.
        v = velocity[2]
        seal = (.27 + .09 * np.exp(-(v / .008)**2)) * np.tanh(v / .003)
        load[2] += self._seal_scale * seal + self._breakaway_N * np.exp(-(v / .004)**2)
        # Smoothly ramp the axial bias on the physics clock, then hold it.
        phase = min(1., self._elapsed_s / 2.6)
        load[2] += self._drift_N * phase**2 * (3. - 2. * phase)
        self._elapsed_s += self.dt
        return load

    def sample(self, actuator_force: np.ndarray) -> np.ndarray:
        """The motor already works against all losses. Add readout noise once."""
        return actuator_force + self._rng.normal(size=8) * self._current_std
