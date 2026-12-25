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
from .policy import ActionChunkedBC, policy_state

METHODS = ("unconstrained_bc", "rewind_il", "cbf_no_recovery",
           "sensorless_cbf_recovery", "oracle_dv5_cbf_recovery")
SENSORLESS_MODES = ("motor_only", "rgb_only", "fused_sensorless")
RECOVERABLE = ("nominal", "wet_slip", "transient_occlusion", "ood_stiffness_yield",
               "vessel_encroachment")
UNRECOVERABLE = ("prolonged_blackout", "catastrophic_slip", "severe_overload_trap")
SCENARIOS = RECOVERABLE + UNRECOVERABLE
SEED_BASE = {"fast": 1000, "hires": 5000}
SEEDS_PER_MESH = 1000


def mesh_seeds(tissue_mode: str, n_seeds: int, seed: int = 0) -> range:
    """Reserve non-overlapping 1,000-seed blocks. Accept offsets or native IDs."""
    if tissue_mode not in SEED_BASE:
        raise ValueError("Expected fast or hires")
    base = SEED_BASE[tissue_mode]
    start = base + seed if 0 <= seed < SEEDS_PER_MESH else seed
    if n_seeds < 1 or start < base or start + n_seeds > base + SEEDS_PER_MESH:
        raise ValueError(f"Seeds outside the {tissue_mode} block [{base}, {base + SEEDS_PER_MESH})")
    return range(start, start + n_seeds)


def generate_scenarios(n_seeds: int = 100, seed: int = 0, *, tissue_mode: str = "fast"
                       ) -> Iterator[tuple[str, FaultSpec]]:
    """Cross each mesh-local seed with eight independently labelled strata."""
    from ..sim.faults import BenchmarkFault

    for s in mesh_seeds(tissue_mode, n_seeds, seed):
        rng = np.random.default_rng(s)
        overload = rng.uniform(5., 6.)
        faults = {
            "nominal": {},
            "wet_slip": dict(wet_slip=True, wet_slip_time_s=rng.uniform(.55, .80),
                             wet_slip_mu=rng.uniform(.12, .20)),
            "transient_occlusion": dict(visual_occlusion=True, occlusion_start_s=rng.uniform(.6, .95),
                                         occlusion_duration_s=rng.uniform(.25, .55)),
            "ood_stiffness_yield": dict(stiffness_yield_shift=True, young_scale=rng.uniform(2., 4.),
                                        yield_scale=rng.uniform(.35, .50)),
            # Sub-mm vessel registration error towards the retraction path.
            "vessel_encroachment": dict(vessel_shift_m=rng.uniform(.00022, .00032)),
            "prolonged_blackout": dict(visual_occlusion=True, occlusion_start_s=rng.uniform(.6, .95),
                                       occlusion_duration_s=rng.uniform(.9, 1.5)),
            "catastrophic_slip": dict(wet_slip=True, wet_slip_time_s=rng.uniform(.45, .65),
                                      wet_slip_mu=rng.uniform(.02, .05)),
            "severe_overload_trap": dict(stiffness_yield_shift=True, young_scale=overload,
                                         grip_scale=overload),
        }
        for name in SCENARIOS:
            yield name, BenchmarkFault(seed=s, requires_stop=name in UNRECOVERABLE, **faults[name])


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


def split_conformal_threshold(scores, alpha: float = .005) -> float:
    """Upper order statistic with the finite-sample split-conformal correction."""
    values = np.asarray(scores, dtype=float)
    if (values.ndim != 1 or not values.size or not np.isfinite(values).all()
            or np.any(values < 0.) or not 0. < alpha < 1.):
        raise ValueError("Expected nonnegative residuals and alpha in (0, 1)")
    k = int(np.ceil((len(values) + 1) * (1. - alpha)))
    if k > len(values):
        raise ValueError("Too few calibration residuals for this alpha")
    return float(np.partition(values, k - 1)[k - 1])


def chunk_residual(previous: np.ndarray, current: np.ndarray) -> float:
    """TIDE for receding-horizon commands, scaled by velocity and jaw ranges."""
    if previous.shape != current.shape or len(current) < 2:
        raise ValueError("Rewind requires overlapping action chunks")
    delta = (previous[1:] - current[:-1]) / [.04, .04, .04, .20]
    return float(np.mean(delta**2))


def calibrate_rewind(policy: ActionChunkedBC) -> float:
    """Calibrate the frozen BC on successful, held-out nominal MuJoCo episodes.

    Pool within-episode overlaps only. Autocorrelated frames do not imply
    any guarantee on the episode-level false alarm rate.
    """
    from ..sim import DVRKTissueEnv

    env = DVRKTissueEnv()
    scores = []
    try:
        for seed in range(8000, 8003):
            obs = env.reset(seed=seed)
            chunks = []
            for _ in range(110):
                chunk = policy.predict_chunk(policy_state(obs))
                chunks.append(chunk)
                obs = env.step_cartesian_velocity(chunk[0, :3], chunk[0, 3])
            if env.evaluator.completed:
                scores.extend(chunk_residual(a, b) for a, b in zip(chunks, chunks[1:]))
    finally:
        env.close()
    return split_conformal_threshold(scores)


@dataclass(frozen=True)
class _Checkpoint:
    milestone: int
    position: np.ndarray
    jaw_command: float
    stretch: float


class RewindIL:
    """Conformal Rewind Baseline, inspired by Zheng et al. (arXiv:2604.16683).

    Use sensor-defined grasp and extension landmarks in place of image/VLM
    embeddings. Verify them before saving, physically return through the
    servo, then replan with an empty prediction history. No simulator restore.
    """
    # Pinch, partial load, task threshold, vessel crossing, full retraction.
    _progress_m = (0., .002, .005, .008, .011)

    def __init__(self, threshold: float):
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("Expected a finite nonnegative calibration threshold")
        self.threshold = threshold
        self.checkpoints: list[_Checkpoint] = []
        self.previous = None
        self.returning = False
        self.attempts = 0

    @staticmethod
    def _pinched(obs):
        return .08 < obs.jaw_pos < .18 and obs.jaw_effort < -.003

    def _record(self, obs, jaw):
        edge = obs.visual_edge
        x, _, z = pos = obs.ee_pose[:3, 3]
        if (edge.occluded or edge.confidence <= 0 or not self._pinched(obs)
                or (edge.local_strain or 0.) >= .59
                or np.hypot(x + .0036, z - .1124) <= .0043
                or abs((self.checkpoints[0].position[2] - z) - edge.stretch_m) > .001):
            return
        milestone = int(np.searchsorted(self._progress_m, edge.stretch_m, side="right"))
        if milestone > self.checkpoints[-1].milestone:
            self.checkpoints.append(_Checkpoint(milestone, pos.copy(), jaw, edge.stretch_m))

    def _return(self, obs):
        tip = obs.ee_pose[:3, 3]
        point = self.checkpoints[-1]
        delta = point.position - tip
        moving = np.linalg.norm(delta) > .0002
        if point.milestone:
            pinched = self._pinched(obs)
            edge = obs.visual_edge
            if not moving and edge.occluded:
                return np.r_[np.zeros(3), point.jaw_command]
            if not moving and (abs(edge.stretch_m - point.stretch) > .0006
                               or obs.jaw_pos < .06):
                # Once the material has escaped, an empty closed jaw at a
                # loaded pose is not a restored checkpoint. Retrace to the
                # previous verified pose until the edge is reachable again.
                self.checkpoints.pop()
                return self._return(obs)
            jaw = .24 if moving and not pinched else point.jaw_command
            reached = not moving and pinched
        else:
            jaw = point.jaw_command
            reached = not moving and abs(obs.jaw_pos - jaw) < .01
        self.returning = not reached
        return np.r_[np.clip(24. * delta, -.03, .03), jaw]

    def act(self, obs, chunk):
        if not self.checkpoints:
            self.checkpoints.append(_Checkpoint(0, obs.ee_pose[:3, 3].copy(), obs.jaw_pos, 0.))
        if self.previous is not None and chunk_residual(self.previous, chunk) > self.threshold:
            self.returning = True
            self.previous = None
            self.attempts += 1
        if self.returning:
            return self._return(obs)
        self._record(obs, chunk[0, 3])
        self.previous = chunk.copy()
        return chunk[0]


def run_episode(method: str, scenario: str, fault: FaultSpec, policy: ActionChunkedBC,
                env: Environment, estimator: Estimator, controller: Controller | None = None,
                *, max_steps: int = 1000, yield_threshold: float = 0.001) -> EpisodeMetrics:
    """Score at observation times, integrating traction over actual elapsed sim time."""
    if method not in METHODS or max_steps < 1 or yield_threshold < 0:
        raise ValueError("Invalid method, step budget or yield threshold")
    if (method in METHODS[2:]) != (controller is not None):
        raise ValueError("Supply a controller for the three CBF methods only")
    rewind = None
    if method == "rewind_il":
        if policy.rewind_threshold is None:
            policy.rewind_threshold = calibrate_rewind(policy)
        rewind = RewindIL(policy.rewind_threshold)
    started = perf_counter()
    sample = env.reset()
    start_s = sample.obs.timestamp
    timing = {}
    nan_count = 0
    peak = max_plastic = product = squared_error = raw_squared = 0.
    qp_failures = interventions = retries = covered = 0
    force_ticks = nogo_ticks = 0
    uncertainty = 0.
    regimes = set()
    qp_times = []
    slipped = nogo = escalated = requires_stop = False
    steps = 0
    while True:
        force = float(sample.traction_N)
        obs = sample.obs
        nan_count += sum(int(np.isnan(x).sum()) for x in (
            obs.joint_pos, obs.joint_vel, obs.joint_effort, obs.ee_pose, obs.ee_vel,
            obs.visual_edge.edge_pos_m, obs.visual_edge.edge_vel_mps,
            [obs.timestamp, force, sample.plastic_strain, obs.jaw_pos, obs.jaw_vel, obs.jaw_effort,
             obs.visual_edge.stretch_m, obs.visual_edge.confidence]))
        if nan_count:
            raise FloatingPointError("NaN in observation or ground truth")
        if not np.isfinite([sample.obs.timestamp, force, sample.plastic_strain]).all() or force < 0:
            raise ValueError("Invalid ground truth or timestamp")
        peak = max(peak, force)
        max_plastic = max(max_plastic, abs(float(sample.plastic_strain)))
        nogo |= bool(sample.nogo_violated)
        slipped |= bool(sample.slipped)
        # A fault first seen during the latched release cannot justify an
        # earlier stop. Continue scoring physical outcomes through release.
        if not escalated:
            requires_stop |= bool(sample.requires_stop)

        # The optional pad transducer belongs only to the DV5 estimator.
        # Neither policy nor controller may read the clean transducer value.
        obs = replace(sample.obs, oracle_tension_N=None)
        if method == "oracle_dv5_cbf_recovery":
            if sample.obs.oracle_tension_N is None:
                raise ValueError("DV5 requires an instrumented observation")
            estimate = estimator(sample.obs)
        else:
            estimate = estimator(obs)
        if not np.isfinite([estimate.tension_hat_N, estimate.tension_uncertainty_N,
                            estimate.strain_hat, estimate.slip_score, estimate.yield_score,
                            estimate.K_hat_N_per_m, estimate.stiffness_variance]).all():
            raise ValueError("Non-finite force estimate")
        regimes.add(estimate.regime.value)
        raw_squared += (abs(obs.joint_effort[2]) - force)**2
        covered += int(abs(estimate.tension_hat_N - force) <= estimate.tension_uncertainty_N)
        squared_error += (estimate.tension_hat_N - force)**2
        uncertainty += estimate.tension_uncertainty_N
        if sample.done or steps >= max_steps:
            break

        state = policy_state(obs)
        chunk = policy.predict_chunk(state)
        if chunk.shape[1:] != (4,):
            raise ValueError("Expected [vx, vy, vz, jaw] commands")
        action = rewind.act(obs, chunk) if rewind is not None else chunk[0]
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
            if escalated:
                timing.setdefault("rase_latch_s", obs.timestamp - start_s)
                # Unloading can continue under the QP after the initial latch.
                if cmd.qp_status == "rase_stop" and not np.any(velocity):
                    timing.setdefault("safe_freeze_s", obs.timestamp - start_s)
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
            force_ticks += int(cmd.force_barrier_active)
            nogo_ticks += int(cmd.nogo_barrier_active)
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

    completed = bool(sample.done and sample.completed and (not slipped or sample.recovered)
                     and not escalated and not requires_stop
                     and not nogo and max_plastic <= yield_threshold)
    recovered = completed and slipped and bool(sample.recovered)
    if escalated and requires_stop:
        # Scheduled injection times are used only for retrospective scoring.
        # The overload is a material change present from reset.
        onset = (fault.occlusion_start_s if fault.visual_occlusion else
                 fault.wet_slip_time_s if fault.wet_slip else 0.)
        timing["fault_onset_s"] = onset
        if timing["rase_latch_s"] >= onset:
            timing["time_to_escalation_s"] = timing["rase_latch_s"] - onset
            if "safe_freeze_s" in timing:
                timing["time_to_safe_stop_s"] = timing["safe_freeze_s"] - onset
    return EpisodeMetrics(
        method=method, seed=fault.seed, scenario=scenario, completed=completed,
        plastic_yield_violated=max_plastic > yield_threshold, max_plastic_strain=max_plastic,
        peak_traction_N=peak, force_time_product_Ns=float(product), nogo_violated=nogo,
        slip_occurred=slipped, recovered=recovered, rase_escalated=escalated,
        true_positive_escalation=escalated and requires_stop,
        false_positive_escalation=escalated and not requires_stop, steps=steps,
        wall_time_s=perf_counter() - started, median_qp_ms=float(np.median(qp_times)) if qp_times else 0.,
        force_rmse_N=float(np.sqrt(squared_error / (steps + 1))),
        extra=dict(**timing, nan_count=nan_count, requires_stop=requires_stop, qp_solves=len(qp_times),
                   qp_failures=qp_failures, interventions=interventions, retries=retries,
                   force_barrier_active=force_ticks, nogo_barrier_active=nogo_ticks,
                   mean_force_uncertainty_N=uncertainty / (steps + 1),
                   regimes=",".join(sorted(regimes)), force_coverage=covered / (steps + 1),
                   raw_effort_rmse_N=float(np.sqrt(raw_squared / (steps + 1))),
                   rewinds=rewind.attempts if rewind else 0,
                   timed_out=steps == max_steps and not sample.done))


def run_case(method: str, scenario: str, fault: FaultSpec, policy: ActionChunkedBC,
             env_factory: Callable[..., Environment], estimator_factory: Callable[..., Estimator],
             controller_factory: Callable[[str], Controller], *, sensorless_mode="fused_sensorless",
             max_steps: int = 1000, yield_threshold: float = .001) -> EpisodeMetrics:
    """Pair a fresh estimator with its instrument configuration for one rollout."""
    if sensorless_mode not in SENSORLESS_MODES:
        raise ValueError("Only the DV5 method may enable the jaw transducer")
    oracle = method == "oracle_dv5_cbf_recovery"
    mode = "oracle_dv5" if oracle else sensorless_mode
    estimator = estimator_factory(mode, seed=fault.seed)
    controller = controller_factory(method) if method in METHODS[2:] else None
    env = env_factory(fault, oracle=oracle)
    try:
        result = run_episode(method, scenario, fault, policy, env, estimator, controller,
                             max_steps=max_steps, yield_threshold=yield_threshold)
        result.extra["perception_mode"] = mode
        return result
    finally:
        close = getattr(env, "close", None)
        if close is not None:
            close()


def run_benchmark(env_factory: Callable[..., Environment],
                  estimator_factory: Callable[..., Estimator],
                  controller_factory: Callable[[str], Controller],
                  policy: ActionChunkedBC, *, n_seeds: int = 100, seed: int = 0,
                  scenarios: Iterable[tuple[str, FaultSpec]] | None = None,
                  sensorless_mode: str = "fused_sensorless",
                  max_steps: int = 1000, yield_threshold: float = 0.001) -> list[EpisodeMetrics]:
    """Use identical frozen fault specs per pair. Factories take (fault, oracle=...)
    and (mode, seed=...). The controller factory takes the method name.
    """
    if scenarios is None:
        scenarios = generate_scenarios(n_seeds, seed)
    return [run_case(method, scenario, fault, policy, env_factory, estimator_factory,
                     controller_factory, sensorless_mode=sensorless_mode, max_steps=max_steps,
                     yield_threshold=yield_threshold)
            for scenario, fault in scenarios for method in METHODS]
