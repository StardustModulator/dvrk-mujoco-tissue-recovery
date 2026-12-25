"""CPU behaviour cloning with a shared, receding-horizon action chunk."""
from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from ..contracts import CRTKObservation


class ExpertEpisode(NamedTuple):
    states: np.ndarray
    actions: np.ndarray


# Noise in standardized feature units, ordered as in policy_state. Stronger
# jitter on velocities discourages copying the current motion after a stall.
_JITTER = np.array([.25, .05, .02, .07, .3, .8, .4, .8, .02, .1, .35])


def policy_state(obs: CRTKObservation) -> np.ndarray:
    """Sensorless features in world axes relative to the nominal bite.

    Orientation is fixed by the Cartesian servo. The last two channels are
    measured motor efforts, available identically to every policy.
    """
    position = obs.ee_pose[:3, 3] - [0., 0., .1204]
    return np.r_[position, obs.jaw_pos, obs.jaw_vel, obs.ee_vel[:3],
                 obs.visual_edge.stretch_m, obs.jaw_effort, obs.joint_effort[2]]


def _expert(obs: CRTKObservation, speed: float) -> np.ndarray:
    """Close on the edge, steer around the vessel and regulate extension."""
    x, y, z = obs.ee_pose[:3, 3]
    # A smooth spatial detour around the known vessel, centered on its axis.
    lateral = .00125 * np.exp(-((z - .1124) / .0035)**2)
    jaw = np.clip(.038 + 1.6 * (obs.jaw_pos - .16), .038, .24)
    engaged = .08 < obs.jaw_pos < .16 and obs.jaw_effort < -.003
    vz = np.clip(20. * (obs.visual_edge.stretch_m - .0128), -speed, .01) if engaged else 0.
    return np.array([30. * (lateral - x), -24. * y, vz, jaw])


@lru_cache(maxsize=32)
def _rollout(seed: int, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Record pre-action observations paired with commands on the real plant."""
    from ..sim import DVRKTissueEnv

    rng = np.random.default_rng(seed)
    env = DVRKTissueEnv(seed=seed, control_dt=dt)
    try:
        # Start with small, physically executed open-jaw alignment errors so
        # that the demonstrations include corrections in both transverse axes.
        offset = rng.uniform([-8e-5, -3e-4, 0.], [8e-5, 3e-4, 0.])
        ticks = max(1, round(.05 / dt))
        for _ in range(ticks):
            obs = env.step_cartesian_velocity(offset / (ticks * dt), .24)
        speed = rng.uniform(.019, .023)
        states, actions = [], []
        for _ in range(round(1.05 / dt)):
            states.append(policy_state(obs))
            action = _expert(obs, speed)
            actions.append(action)
            obs = env.step_cartesian_velocity(action[:3], action[3])
        if not env.evaluator.completed:
            raise RuntimeError(f"Expert did not sustain a safe nominal hold for seed {seed}")
        return np.asarray(states), np.asarray(actions)
    finally:
        env.close()


def scripted_demos(n: int = 5, seed: int = 0, dt: float = .01):
    """Deterministic closed-loop MuJoCo expert episodes, cached in memory."""
    if n < 1 or seed < 0 or not 0 < dt <= .01:
        raise ValueError("Expected positive count, nonnegative seed and dt in (0, .01]")
    for i in range(seed, seed + n):
        states, actions = _rollout(i, dt)
        yield ExpertEpisode(states.copy(), actions.copy())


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
        self.rewind_threshold: float | None = None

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
        demos = list(demos)
        if not demos:
            raise ValueError("At least one demonstration is required")
        augment = all(isinstance(d, ExpertEpisode) for d in demos)
        examples = [self._examples(x, y) for x, y in demos]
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
        self.rewind_threshold = None
        first = [np.zeros_like(p) for p in self.params]
        second = [np.zeros_like(p) for p in self.params]
        step = 0
        for _ in range(self.epochs):
            order = rng.permutation(len(x))
            for i in range(0, len(x), self.batch_size):
                idx = order[i:i + self.batch_size]
                xb = x[idx]
                if augment:
                    xb += rng.normal(0., _JITTER, size=xb.shape)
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
        """Replan each control tick. The flap task uses [vx, vy, vz, jaw]."""
        state = policy_state(obs) if isinstance(obs, CRTKObservation) else obs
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
