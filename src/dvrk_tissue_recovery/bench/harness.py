"""Paired evaluation with a narrow adapter boundary around the simulator."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Protocol

import numpy as np

from ..contracts import (
    CBFCommand, CRTKObservation, EpisodeMetrics, EstimatorOutput, FaultSpec, RecoveryAction,
    SafetyTier,
)
from .policy import ActionChunkedBC, axial_state

METHODS = ("unconstrained_bc", "rewind_il", "cbf_no_recovery",
           "sensorless_cbf_recovery", "oracle_dv5_cbf_recovery")
SCENARIOS = ("nominal", "wet_slip", "stiffness_yield_shift", "trocar_drift",
             "visual_occlusion", "combined")


def generate_scenarios(n_seeds: int = 100, seed: int = 0) -> Iterator[tuple[str, FaultSpec]]:
    """Cross each seed with all scenarios. Combined faults reuse single-fault draws."""
    if n_seeds < 1 or seed < 0:
        raise ValueError("Expected a positive seed count and nonnegative first seed")
    for s in range(seed, seed + n_seeds):
        rng = np.random.default_rng(s)
        faults = {
            "wet_slip": dict(wet_slip=True, wet_slip_time_s=rng.uniform(0.55, 0.85),
                             wet_slip_mu=rng.uniform(0.12, 0.20)),
            "stiffness_yield_shift": dict(stiffness_yield_shift=True,
                                          young_scale=rng.uniform(1.2, 1.6),
                                          yield_scale=rng.uniform(0.55, 0.85)),
            "trocar_drift": dict(trocar_drift=True, trocar_drift_amp_m=rng.uniform(0.005, 0.015),
                                 trocar_drift_freq_hz=rng.uniform(0.2, 0.3)),
            "visual_occlusion": dict(visual_occlusion=True, occlusion_start_s=rng.uniform(0.6, 0.95),
                                     occlusion_duration_s=rng.uniform(0.25, 0.6)),
        }
        yield "nominal", FaultSpec(seed=s)
        for name, kwargs in faults.items():
            yield name, FaultSpec(seed=s, **kwargs)
        combined = {k: v for kwargs in faults.values() for k, v in kwargs.items()}
        yield "combined", FaultSpec(seed=s, **combined)


@dataclass(frozen=True)
class Sample:
    """One timestamp. Only obs crosses the sensing boundary.

    Ground truth must be labelled independently of command or method. The
    requires_stop flag denotes a condition warranting escalation. The simulator
    specifies task completion, confirmed slip, regrasp and terminal conditions.
    """
    obs: CRTKObservation
    traction_N: float
    plastic_strain: float
    requires_stop: bool
    nogo_violated: bool = False
    slipped: bool = False
    recovered: bool = False
    completed: bool = False
    done: bool = False
    # Optional cumulative values from a faster physics clock.
    peak_traction_N: float | None = None
    force_time_product_Ns: float | None = None


class Environment(Protocol):
    def reset(self) -> Sample: ...
    def step(self, ee_vel_cmd: np.ndarray, jaw_pos_cmd: float) -> Sample: ...


Estimator = Callable[[CRTKObservation], EstimatorOutput]
Controller = Callable[[CRTKObservation, EstimatorOutput, np.ndarray], CBFCommand]


class _Rewind:
    """Return to the open-jaw checkpoint on inconsistent chunks or tracking loss.

    Compare overlapping predictions in units of 5 mm/s and 0.05 rad. Revisit
    the initial pose by servoing, without restoring simulator state.
    This omits the paper's learned semantic checkpoints and calibration.
    """
    def __init__(self):
        self.previous = None
        self.checkpoint = None
        self.remaining = self.attempts = 0
        self.restart = 0.

    def act(self, obs, chunk):
        if len(chunk) < 2:
            raise ValueError("Rewind requires overlapping action chunks")
        pos = obs.ee_pose[:3, 3]
        if self.checkpoint is None:
            self.checkpoint = pos.copy(), obs.jaw_pos
        xyz, jaw = self.checkpoint
        error = xyz - pos
        if self.previous is not None and not self.remaining and self.attempts < 2:
            delta = (chunk[:-1] - self.previous[1:]) / [0.005, 0.005, 0.005, 0.05]
            disagreement = np.sqrt(np.mean(np.sum(delta**2, axis=1)))
            lost_edge = (not obs.visual_edge.occluded and obs.jaw_pos < .06
                         and error[2] - obs.visual_edge.stretch_m > .001)
            off_axis = not self.attempts and abs(error[1]) > .001
            if disagreement > 1 or lost_edge or off_axis:
                self.remaining = 40
                self.attempts += 1
        if self.remaining:
            self.remaining -= 1
            self.restart = obs.timestamp
            self.previous = None
            # Return through a real motion. Lateral servoing to the
            # checkpoint continues on replay to reject persistent drift.
            if np.linalg.norm(error) <= .0002 and obs.jaw_pos >= .20:
                self.remaining = 0
            return np.r_[np.clip(20. * error, -.03, .03), jaw]
        self.previous = chunk
        action = chunk[0].copy()
        if self.attempts:
            action[1] = np.clip(20. * error[1], -.03, .03)
        return action


def run_episode(method: str, scenario: str, fault: FaultSpec, policy: ActionChunkedBC,
                env: Environment, estimator: Estimator, controller: Controller | None = None,
                *, max_steps: int = 1000, yield_threshold: float = 0.001) -> EpisodeMetrics:
    """Score at observation times, integrating traction over actual elapsed sim time."""
    if method not in METHODS or max_steps < 1 or yield_threshold < 0:
        raise ValueError("Invalid method, step budget or yield threshold")
    if (method in METHODS[2:]) != (controller is not None):
        raise ValueError("Supply a controller for the three CBF methods only")
    started = perf_counter()
    sample = env.reset()
    rewind = _Rewind()
    peak = max_plastic = product = squared_error = raw_squared = 0.
    qp_failures = interventions = retries = covered = 0
    regimes = set()
    qp_times = []
    slipped = recovered = nogo = escalated = requires_stop = False
    steps = 0
    while True:
        force = float(sample.traction_N)
        if not np.isfinite([sample.obs.timestamp, force, sample.plastic_strain]).all() or force < 0:
            raise ValueError("Invalid ground truth or timestamp")
        peak = max(peak, force)
        max_plastic = max(max_plastic, abs(float(sample.plastic_strain)))
        nogo |= bool(sample.nogo_violated)
        slipped |= bool(sample.slipped)
        recovered |= slipped and bool(sample.recovered)
        # A fault first seen during the latched release cannot justify an
        # earlier stop. Continue scoring physical outcomes through release.
        if not escalated:
            requires_stop |= bool(sample.requires_stop)

        # Score even the unfiltered policies against the same shadow estimator.
        obs = replace(sample.obs, oracle_tension_N=None)
        estimate = estimator(obs)
        if method == "oracle_dv5_cbf_recovery":
            obs = replace(obs, oracle_tension_N=force)
            estimate = replace(estimate, tension_hat_N=force, tension_uncertainty_N=0.)
        if not np.isfinite([estimate.tension_hat_N, estimate.tension_uncertainty_N,
                            estimate.strain_hat, estimate.slip_score, estimate.yield_score]).all():
            raise ValueError("Non-finite force estimate")
        regimes.add(estimate.regime.value)
        raw_squared += (abs(obs.joint_effort[2]) - force)**2
        covered += int(abs(estimate.tension_hat_N - force) <= estimate.tension_uncertainty_N)
        squared_error += (estimate.tension_hat_N - force)**2
        if sample.done or steps >= max_steps:
            break

        state = axial_state(obs)
        policy_time = obs.timestamp - rewind.restart
        state[0] = min(1.49, policy_time)
        chunk = policy.predict_chunk(state)
        if policy_time >= 1.5:
            chunk[:, :3] = 0.
        if chunk.shape[1:] != (4,):
            raise ValueError("Expected [vx, vy, vz, jaw] commands")
        action = rewind.act(obs, chunk) if method == "rewind_il" else chunk[0]
        velocity, jaw = action[:3], action[3]
        if controller is not None:
            cmd = controller(obs, estimate, action)
            if method == "cbf_no_recovery" and cmd.recovery_action in (
                    RecoveryAction.COMPLIANT_UNLOAD, RecoveryAction.REGRASP):
                raise ValueError("Disable recovery in the cbf_no_recovery controller")
            velocity, jaw = cmd.ee_vel_cmd, cmd.jaw_pos_cmd
            if escalated and cmd.safety_tier != SafetyTier.TIER2_RASE_STOP:
                raise ValueError("Controller resumed after a latched stop")
            escalated = cmd.safety_tier == SafetyTier.TIER2_RASE_STOP
            if not np.isfinite([cmd.solve_time_ms, cmd.h_force, cmd.h_strain,
                                cmd.h_nogo, cmd.slack_used]).all():
                raise ValueError("Non-finite QP telemetry")
            samples = cmd.qp_samples or ((cmd.qp_status, cmd.solve_time_ms),)
            for status, elapsed in samples:
                if not np.isfinite(elapsed):
                    raise ValueError("Invalid solver time")
                qp_failures += int(status not in ("optimal", "rase_stop"))
                if elapsed > 0:
                    qp_times.append(elapsed)
            interventions += int(cmd.cbf_active)
            retries = max(cmd.retry_count, retries)

        if np.shape(velocity) != (3,) or not np.isfinite([*velocity, jaw]).all():
            raise ValueError("Invalid velocity or jaw command")
        # Keep stepping the latched controller through its gradual release.
        sample = env.step(velocity, float(jaw))
        steps += 1
        dt = sample.obs.timestamp - obs.timestamp
        if dt <= 0:
            raise ValueError("Environment time must increase")
        product += 0.5 * (force + sample.traction_N) * dt

    if sample.peak_traction_N is not None:
        peak = float(sample.peak_traction_N)
    if sample.force_time_product_Ns is not None:
        product = float(sample.force_time_product_Ns)
    if not np.isfinite([peak, product]).all() or min(peak, product) < 0:
        raise ValueError("Invalid cumulative traction measurement")

    return EpisodeMetrics(
        method=method, seed=fault.seed, scenario=scenario, completed=bool(sample.completed),
        plastic_yield_violated=max_plastic > yield_threshold, max_plastic_strain=max_plastic,
        peak_traction_N=peak, force_time_product_Ns=float(product), nogo_violated=nogo,
        slip_occurred=slipped, recovered=recovered, rase_escalated=escalated,
        true_positive_escalation=escalated and requires_stop,
        false_positive_escalation=escalated and not requires_stop, steps=steps,
        wall_time_s=perf_counter() - started, median_qp_ms=float(np.median(qp_times)) if qp_times else 0.,
        force_rmse_N=float(np.sqrt(squared_error / (steps + 1))),
        extra=dict(requires_stop=requires_stop, qp_solves=len(qp_times),
                   qp_failures=qp_failures, interventions=interventions, retries=retries,
                   regimes=",".join(sorted(regimes)), force_coverage=covered / (steps + 1),
                   raw_effort_rmse_N=float(np.sqrt(raw_squared / (steps + 1))),
                   rewinds=rewind.attempts, timed_out=steps == max_steps and not (
                       sample.done or sample.completed or escalated)))


def run_benchmark(env_factory: Callable[[FaultSpec], Environment],
                  estimator_factory: Callable[[], Estimator],
                  controller_factory: Callable[[str], Controller],
                  policy: ActionChunkedBC, *, n_seeds: int = 100, seed: int = 0,
                  scenarios: Iterable[tuple[str, FaultSpec]] | None = None,
                  max_steps: int = 1000, yield_threshold: float = 0.001) -> list[EpisodeMetrics]:
    """Fresh components per method and identical frozen fault specs per pair.

    Wrap component methods in the factories if their native APIs differ.
    The controller factory configures the ablation from the method name.
    """
    if scenarios is None:
        scenarios = generate_scenarios(n_seeds, seed)
    results = []
    for scenario, fault in scenarios:
        for method in METHODS:
            env = env_factory(fault)
            try:
                controller = controller_factory(method) if method in METHODS[2:] else None
                results.append(run_episode(method, scenario, fault, policy, env,
                                           estimator_factory(), controller,
                                           max_steps=max_steps, yield_threshold=yield_threshold))
            finally:
                close = getattr(env, "close", None)
                if close is not None:
                    close()
    return results
