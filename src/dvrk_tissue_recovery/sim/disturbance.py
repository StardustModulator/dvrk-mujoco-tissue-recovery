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
        # Let the constraint solver handle stiction at zero velocity.
        drives = model.jnt_dofadr[model.actuator_trnid[:, 0]]
        model.dof_frictionloss[drives] += self._coulomb
        model.dof_damping[drives] += self._viscous
        self.dt = model.opt.timestep
        self.reset(seed)

    def reset(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self._loading = np.zeros(8)

    def load(self, velocity: np.ndarray) -> np.ndarray:
        """Dahl friction memory traverses the cable take-up on reversal."""
        travel = velocity * self.dt / self._takeup
        self._loading = (self._loading + travel) / (1. + np.abs(travel))
        load = self._preload * self._loading
        # Sliding seal on the insertion axis, with higher breakaway drag.
        v = velocity[2]
        load[2] += (.27 + .09 * np.exp(-(v / .008)**2)) * np.tanh(v / .003)
        return load

    def sample(self, actuator_force: np.ndarray) -> np.ndarray:
        """The motor already works against all losses. Add readout noise once."""
        return actuator_force + self._rng.normal(size=8) * self._current_std
