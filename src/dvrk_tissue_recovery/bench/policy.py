"""CPU behaviour cloning with a shared, receding-horizon action chunk."""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from ..contracts import CRTKObservation


def axial_state(obs: CRTKObservation) -> np.ndarray:
    """Clock, jaw angle, visible extension and axial velocity for the anchored flap."""
    return np.array([obs.timestamp, obs.jaw_pos, obs.visual_edge.stretch_m, obs.ee_vel[2]])


def scripted_demos(n: int = 24, seed: int = 0, dt: float = 0.01):
    """Generate inexpensive kinematic close/pull/hold demonstrations in SI units.

    The nominal stroke is down (-Z). These training traces contain no simulator
    labels and make no assertion about whether contact actually succeeds.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(0, 1.5, dt)
    noise = np.random.default_rng(seed + 33)
    for _ in range(n):
        start = rng.uniform(0.29, 0.33)
        duration = rng.uniform(0.65, 0.85)
        stroke = rng.uniform(0.0128, 0.0136)
        angle = 0.24 - 0.202 * np.clip((t - 0.08) / 0.15, 0, 1)
        phase = np.clip((t - start) / duration, 0, 1) * np.pi
        stretch = stroke * (1 - np.cos(phase)) / 2
        vz = -stroke * np.pi * np.sin(phase) / (2 * duration)
        # The nominal loaded hinge sits at 0.142 rad in Gate 0. Separate
        # the expected measured opening from the smaller closure command.
        states = np.column_stack((t, np.maximum(angle, .142), stretch, vz))
        actions = np.column_stack((np.zeros((len(t), 2)), vz, angle))
        # Perturb observed jaw, edge and velocity independently of targets.
        # Otherwise a low-MSE solution just echoes the current jaw and speed.
        states[:, 1:] += noise.normal(0, [.055, .001, .005], size=(len(t), 3))
        yield states, np.vstack((actions[1:], actions[-1]))


class ActionChunkedBC:
    """Two affine layers, tanh hidden units and mini-batch Adam.

    Each demonstration is a pair of (T, D) states and (T, A) actions.
    Targets repeat the final command at episode boundaries. A single pair
    or pre-chunked (T, horizon, A) targets are also accepted.
    """

    def __init__(self, horizon: int = 5, hidden_dim: int = 48, seed: int = 0,
                 epochs: int = 160, batch_size: int = 128, learning_rate: float = 0.005):
        if min(horizon, hidden_dim, epochs, batch_size, learning_rate) <= 0:
            raise ValueError("Network and optimizer settings must be positive")
        self.horizon, self.hidden_dim, self.seed = horizon, hidden_dim, seed
        self.epochs, self.batch_size, self.learning_rate = epochs, batch_size, learning_rate
        self.params: list[np.ndarray] = []

    def _examples(self, states, actions):
        x, y = np.asarray(states, float), np.asarray(actions, float)
        if x.ndim != 2 or y.ndim not in (2, 3) or not x.size or not y.size or len(x) != len(y):
            raise ValueError("Expected nonempty aligned state and action matrices")
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("Non-finite demonstration")
        if y.ndim == 2:
            indices = np.arange(len(y))[:, None] + np.arange(self.horizon)
            y = y[np.minimum(indices, len(y) - 1)]
        elif y.shape[1] != self.horizon:
            raise ValueError("Incorrect action horizon")
        return x, y.reshape(len(x), -1)

    def fit(self, demos: Iterable[tuple[ArrayLike, ArrayLike]]) -> ActionChunkedBC:
        if isinstance(demos, tuple) and len(demos) == 2 and isinstance(demos[0], np.ndarray):
            demos = [demos]
        examples = [self._examples(x, y) for x, y in demos]
        if not examples:
            raise ValueError("At least one demonstration is required")
        x, y = (np.concatenate(parts) for parts in zip(*examples))
        self.x_mean, self.x_scale = x.mean(0), x.std(0)
        self.y_mean, self.y_scale = y.mean(0), y.std(0)
        self.x_scale[self.x_scale < 1e-10] = 1.
        self.y_scale[self.y_scale < 1e-10] = 0.  # Preserve truly constant commands.
        x = (x - self.x_mean) / self.x_scale
        y = (y - self.y_mean) / np.where(self.y_scale > 0, self.y_scale, 1.)

        rng = np.random.default_rng(self.seed)
        h = self.hidden_dim
        w1 = rng.normal(0, x.shape[1] ** -0.5, (x.shape[1], h))
        w2 = rng.normal(0, h ** -0.5, (h, y.shape[1]))
        b1, b2 = np.zeros(h), np.zeros(y.shape[1])
        self.params = [w1, b1, w2, b2]
        first = [np.zeros_like(p) for p in self.params]
        second = [np.zeros_like(p) for p in self.params]
        step = 0
        for _ in range(self.epochs):
            order = rng.permutation(len(x))
            for i in range(0, len(x), self.batch_size):
                idx = order[i:i + self.batch_size]
                xb = x[idx]
                hidden = np.tanh(xb @ w1 + b1)
                error = (hidden @ w2 + b2 - y[idx]) / len(idx)
                back = (error @ w2.T) * (1 - hidden**2)
                grads = (xb.T @ back, back.sum(0), hidden.T @ error, error.sum(0))
                step += 1
                for p, g, m, v in zip(self.params, grads, first, second):
                    m[:] = 0.9 * m + 0.1 * g
                    v[:] = 0.999 * v + 0.001 * g**2
                    p -= self.learning_rate * (m / (1 - 0.9**step)) / (
                        np.sqrt(v / (1 - 0.999**step)) + 1e-8)
        return self

    def predict_chunk(self, state: ArrayLike) -> np.ndarray:
        """Return (..., horizon, action_dim), also accepting batches."""
        if not self.params:
            raise RuntimeError("Fit or load a policy first")
        x = np.asarray(state, float)
        if x.shape[-1:] != self.x_mean.shape or not np.isfinite(x).all():
            raise ValueError("Invalid state dimension or non-finite input")
        w1, b1, w2, b2 = self.params
        hidden = np.tanh(((x - self.x_mean) / self.x_scale) @ w1 + b1)
        y = (hidden @ w2 + b2) * self.y_scale + self.y_mean
        return y.reshape(*x.shape[:-1], self.horizon, -1)

    def act(self, obs: CRTKObservation | ArrayLike) -> np.ndarray:
        """Replan each control tick. The axial task uses [vx, vy, vz, jaw]."""
        state = axial_state(obs) if isinstance(obs, CRTKObservation) else obs
        return self.predict_chunk(state)[0]

    def save(self, path: str | Path) -> None:
        if not self.params:
            raise RuntimeError("Fit or load a policy first")
        with Path(path).open("wb") as f:
            np.savez(f, horizon=self.horizon, x_mean=self.x_mean, x_scale=self.x_scale,
                     y_mean=self.y_mean, y_scale=self.y_scale, w1=self.params[0],
                     b1=self.params[1], w2=self.params[2], b2=self.params[3])

    @classmethod
    def load(cls, path: str | Path) -> ActionChunkedBC:
        with np.load(path, allow_pickle=False) as d:
            model = cls(horizon=int(d["horizon"]), hidden_dim=len(d["b1"]))
            model.params = [d[key] for key in ("w1", "b1", "w2", "b2")]
            model.x_mean, model.x_scale = d["x_mean"], d["x_scale"]
            model.y_mean, model.y_scale = d["y_mean"], d["y_scale"]
        return model
