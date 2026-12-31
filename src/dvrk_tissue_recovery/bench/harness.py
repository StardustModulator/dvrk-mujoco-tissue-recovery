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
from ..control.recovery import BLACKOUT_TIMEOUT_S, MAX_RETRIES, REGRASP_MODES, RegraspMode
from ..control.registration import REGISTRATION_MODES, RegistrationMode
from .policy import ActionChunkedBC, policy_state

BC_METHODS = ("unconstrained_bc", "raw_bc_cbf", "bc_cbf_recovery")
METHODS = (*BC_METHODS, "qp_supervisor_direct", "reactive_admittance", "simple_backoff_stop",
           "cbf_no_recovery", "sensorless_cbf_recovery", "dv5_wrist_ft_cbf")
# The v5 factorial crosses these five with every regrasp mode. All share one
# retry budget, blackout timer and latched stop (control/recovery.py).
# With a matched mode qp_supervisor_direct and sensorless_cbf_recovery are the
# same controller, so the ten arms hold eight distinct ones. The duplicates
# check determinism and are never independent evidence.
FACTORIAL_METHODS = ("sensorless_cbf_recovery", "simple_backoff_stop", "qp_supervisor_direct",
                     "dv5_wrist_ft_cbf", "bc_cbf_recovery")
FACTORIAL_ARMS = tuple((method, mode) for method in FACTORIAL_METHODS for mode in REGRASP_MODES)
# Methods whose vessel barrier follows a registration mode. The backoff has none
# before its stop. The pre-registration crosses only the first with these modes.
REGISTRATION_METHODS = tuple(m for m in FACTORIAL_METHODS if m != "simple_backoff_stop")
SENSORLESS_MODES = ("motor_only", "rgb_only", "fused_sensorless")
# Out-of-margin registration is a stress test, scored for completion and
# vessel intrusion like any other trial without a required stop.
RECOVERABLE = ("nominal", "wet_slip", "friable_yield", "transient_occlusion",
               "vessel_in_margin", "vessel_out_of_margin")
UNRECOVERABLE = ("prolonged_blackout", "catastrophic_slip")
SCENARIOS = RECOVERABLE + UNRECOVERABLE
SPLIT_SEEDS = {
    "dev": {"fast": (1000, 80), "hires": (5000, 24)},
    "test": {"fast": (3000, 160), "hires": (7000, 80)},
}
SEED_BASE = {mesh: start for mesh, (start, _) in SPLIT_SEEDS["dev"].items()}
SEEDS_PER_MESH = 3000


def mesh_seeds(tissue_mode: str, n_seeds: int, seed: int = 0) -> range:
    """Accept native IDs or small offsets below the first native ID."""
    if tissue_mode not in SEED_BASE:
        raise ValueError("Expected fast or hires")
    base = SEED_BASE[tissue_mode]
    start = base + seed if 0 <= seed < min(SEED_BASE.values()) else seed
    if n_seeds < 1 or start < base or start + n_seeds > base + SEEDS_PER_MESH:
        raise ValueError(f"Seeds outside the {tissue_mode} block [{base}, {base + SEEDS_PER_MESH})")
    return range(start, start + n_seeds)


# Kept out of SPLIT_SEEDS, so the v4 sweep and its CLI cannot reach a v5 seed.
V5_SPLIT_SEEDS = {
    "dev": {"fast": (4000, 60), "hires": (4500, 20)},
    "test": {"fast": (8000, 120), "hires": (9000, 60)},
}


def v5_mesh_seeds(tissue_mode: str, n_seeds: int, seed: int = 0) -> range:
    """Native IDs inside one v5 split, or small offsets into the development split."""
    if tissue_mode not in SEED_BASE:
        raise ValueError("Expected fast or hires")
    start = V5_SPLIT_SEEDS["dev"][tissue_mode][0] + seed if 0 <= seed < min(SEED_BASE.values()) else seed
    for split in V5_SPLIT_SEEDS.values():
        base, count = split[tissue_mode]
        if n_seeds >= 1 and base <= start and start + n_seeds <= base + count:
            return range(start, start + n_seeds)
    raise ValueError(f"Seeds outside the v5 {tissue_mode} splits")


def belongs_to_mesh(tissue_mode: str, seed: int) -> bool:
    """Whether a benchmark seed was allocated to this mesh, in v4 or in v5."""
    return (seed in mesh_seeds(tissue_mode, SEEDS_PER_MESH)
            or any(base <= seed < base + count for base, count in
                   (split[tissue_mode] for split in V5_SPLIT_SEEDS.values())))


def _vessel_shift(rng, low, high, half_angle):
    """Draw in the X-Z plane normal to the nominal vessel, around +X."""
    theta = rng.uniform(-half_angle, half_angle)
    radius = rng.uniform(low, high)
    return (float(radius * np.cos(theta)), 0., float(radius * np.sin(theta)))


def generate_scenarios(n_seeds: int = 100, seed: int = 0, *, tissue_mode: str = "fast"
                       ) -> Iterator[tuple[str, FaultSpec]]:
    """Cross each mesh-local seed with eight independently labelled strata."""
    from ..sim.faults import BenchmarkFault

    for s in mesh_seeds(tissue_mode, n_seeds, seed):
        rng = np.random.default_rng(s)
        young = rng.uniform(.85, 1.15)
        # Fast/hires MJCF stretch yields are 1.45/1.8. At half scale a
        # dev pull first crosses 0.001 plastic strain near 1.55 N on both
        # meshes. Partially compensate the load shift with stiffness.
        friable_scale = .50 / np.sqrt(young)
        faults = {
            "nominal": {},
            # Persistent low friction on both pads and the flap. A lighter
            # retraction can still hold after the loaded bite slides out.
            "wet_slip": dict(wet_slip=True, wet_slip_time_s=rng.uniform(.55, .80),
                             wet_slip_mu=rng.uniform(.090, .105)),
            "friable_yield": dict(stiffness_yield_shift=True, young_scale=young,
                                   yield_scale=float(friable_scale)),
            "transient_occlusion": dict(visual_occlusion=True, occlusion_start_s=rng.uniform(.6, .95),
                                         occlusion_duration_s=rng.uniform(.30, .70)),
            "vessel_in_margin": dict(vessel_shift_xyz_m=_vessel_shift(rng, .00020, .00045, np.pi)),
            # Stress beyond the engineering reserve, biased toward the pull path.
            "vessel_out_of_margin": dict(
                vessel_shift_xyz_m=_vessel_shift(rng, .00060, .00140, np.pi / 3)),
            "prolonged_blackout": dict(visual_occlusion=True, occlusion_start_s=rng.uniform(.6, .95),
                                       occlusion_duration_s=rng.uniform(.70, 1.35)),
            "catastrophic_slip": dict(wet_slip=True, wet_slip_time_s=rng.uniform(.45, .65),
                                      wet_slip_mu=rng.uniform(.005, .020)),
        }
        for name in SCENARIOS:
            yield name, BenchmarkFault(seed=s, requires_stop=name in UNRECOVERABLE, **faults[name])


# Child stream of the v5 faults. Stream 1 is the camera noise, 3 the plant.
FAULT_STREAM = 2
# A blackout is one continuous family across the timer, so its label is per draw.
V5_MAIN = ("nominal", "wet_slip", "friable_yield", "blackout", "vessel_shift", "catastrophic_slip")
V5_OOD = ("wet_friction_sweep", "material_ood")
# Never run in closed loop before the held-out run, except to see that they do not crash.
V5_UNSEEN = ("creep_stick_slip", "partial_bite_loss", "slip_during_occlusion")
V5_SCENARIOS = V5_MAIN + V5_OOD + V5_UNSEEN


def _shift_3d(rng, radius):
    """Uniform direction on the sphere. Uniform magnitude from zero to `radius`."""
    r = rng.uniform(0., radius)
    along = rng.uniform(-1., 1.)  # the nominal vessel lies along Y
    phi = rng.uniform(-np.pi, np.pi)
    across = r * np.sqrt(1. - along**2)
    return (float(across * np.cos(phi)), float(r * along), float(across * np.sin(phi)))


def generate_v5_scenarios(n_seeds: int = 60, seed: int = 0, *, tissue_mode: str = "fast"
                          ) -> Iterator[tuple[str, FaultSpec]]:
    """Cross each v5 seed with every v5 family.

    Each range is one uniform interval. None ends on the blackout timer, a vessel
    reserve, a slip-detector scale or a selector constant. Append new draws at the
    end, or every later draw of every seed changes.
    """
    from ..sim.faults import BenchmarkFault

    for s in v5_mesh_seeds(tissue_mode, n_seeds, seed):
        rng = np.random.default_rng([s, FAULT_STREAM])

        def slip(low, high, after=.55, before=.80):
            return dict(wet_slip=True, wet_slip_time_s=rng.uniform(after, before),
                        wet_slip_mu=rng.uniform(low, high))

        def material(low, high, **thickness):
            young = rng.uniform(low, high)
            # Compensate part of the load shift, as in v4.
            return dict(stiffness_yield_shift=True, young_scale=young,
                        yield_scale=float(.50 / np.sqrt(young)), **thickness)

        faults = {
            "nominal": {},
            "wet_slip": slip(.090, .140),
            "friable_yield": material(.85, 1.15),
            "blackout": dict(visual_occlusion=True, occlusion_start_s=rng.uniform(.6, .95),
                             occlusion_duration_s=rng.uniform(.15, 1.45)),
            "vessel_shift": dict(vessel_shift_xyz_m=_shift_3d(rng, .00205)),
            "catastrophic_slip": slip(.005, .050, .45, .65),
            "wet_friction_sweep": slip(.05, .25),
            "material_ood": material(.65, 1.45, thickness_scale=rng.uniform(.80, 1.25)),
            "creep_stick_slip": dict(
                creep_stick_slip=True, creep_start_s=rng.uniform(.55, .80),
                creep_duration_s=rng.uniform(.45, .95), creep_freq_hz=rng.uniform(2.5, 7.),
                creep_mu_low=rng.uniform(.04, .13), creep_mu_high=rng.uniform(.16, .31)),
            "partial_bite_loss": dict(
                partial_bite_loss=True, bite_loss_time_s=rng.uniform(.55, .80),
                bite_loss_grip=rng.uniform(.04, .19)),
        }
        # The friction drops while the view is dark. No arm can regrasp before it sees
        # again, and a regrasp needs about 1.3 s to end in a hold, so the view returns
        # early. The `blackout` family is the one that crosses the timer.
        start, duration = rng.uniform(.48, .62), rng.uniform(.26, .42)
        faults["slip_during_occlusion"] = dict(
            visual_occlusion=True, occlusion_start_s=start, occlusion_duration_s=duration,
            wet_slip=True, wet_slip_time_s=float(start + duration * rng.uniform(.15, .85)),
            wet_slip_mu=rng.uniform(.090, .140))
        for name in V5_SCENARIOS:
            fault = faults[name]
            stop = (name == "catastrophic_slip"
                    or fault.get("occlusion_duration_s", 0.) > BLACKOUT_TIMEOUT_S)
            yield name, BenchmarkFault(seed=s, requires_stop=stop, **fault)


# Add a new generator here. The anti-leakage tests compare the bounds of each one
# after v4 with the controller thresholds.
FAULT_GENERATORS = {"v4": generate_scenarios, "v5": generate_v5_scenarios}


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


# Outside every benchmark split, including the v5 blocks from 4000 upwards.
REWIND_CALIBRATION_SEEDS = range(100, 103)


def calibrate_rewind(policy: ActionChunkedBC) -> float:
    """Calibrate the frozen BC on successful, held-out nominal MuJoCo episodes.

    Pool within-episode overlaps only. Autocorrelated frames do not imply
    any guarantee on the episode-level false alarm rate.
    """
    from ..sim import DVRKTissueEnv

    env = DVRKTissueEnv()
    scores = []
    try:
        for seed in REWIND_CALIBRATION_SEEDS:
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


def run_episode(method: str, scenario: str, fault: FaultSpec, policy: ActionChunkedBC | None,
                env: Environment, estimator: Estimator, controller: Controller | None = None,
                *, max_steps: int = 1000, yield_threshold: float = 0.001,
                registration_mode: RegistrationMode = "v4_fixed") -> EpisodeMetrics:
    """Score at observation times, integrating traction over actual elapsed sim time."""
    if method not in METHODS or max_steps < 1 or yield_threshold < 0:
        raise ValueError("Invalid method, step budget or yield threshold")
    if (method != "unconstrained_bc") != (controller is not None):
        raise ValueError("Supply a controller for every method except unconstrained_bc")
    started = perf_counter()
    sample = env.reset()
    start_s = sample.obs.timestamp
    extra = {}
    nan_count = 0
    peak = max_plastic = product = squared_error = raw_squared = 0.
    qp_failures = interventions = retries = covered = 0
    nominal_squared = 0.
    nominal_samples = 0
    force_ticks = nogo_ticks = 0
    uncertainty = 0.
    regimes = set()
    strategies = []
    qp_times = []
    slipped = nogo = escalated = requires_stop = False
    steps = 0
    blind_s = 0.
    while True:
        force = float(sample.traction_N)
        obs = sample.obs
        nan_count += sum(int(np.isnan(x).sum()) for x in (
            obs.joint_pos, obs.joint_vel, obs.joint_effort, obs.ee_pose, obs.ee_vel,
            obs.visual_edge.edge_pos_m, obs.visual_edge.edge_vel_mps,
            [obs.timestamp, force, sample.plastic_strain, obs.jaw_pos, obs.jaw_vel, obs.jaw_effort,
             obs.visual_edge.stretch_m, obs.visual_edge.confidence]))
        if obs.vessel is not None:
            nan_count += int(np.isnan([*obs.vessel.center_m, obs.vessel.std_m,
                                       obs.vessel.confidence]).sum())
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
        # Likewise, the true vessel pose belongs only to its oracle mode.
        if registration_mode != "oracle_pose":
            obs = replace(obs, oracle_vessel_center_m=None)
        elif obs.oracle_vessel_center_m is None:
            raise ValueError("oracle_pose requires an instrumented observation")
        if registration_mode != "rgb_online":
            obs = replace(obs, vessel=None)
        elif obs.vessel is None:
            raise ValueError("rgb_online requires an endoscopic registration")
        if method == "dv5_wrist_ft_cbf":
            if sample.obs.oracle_tension_N is None:
                raise ValueError("DV5 requires an instrumented observation")
            estimate = estimator(replace(obs, oracle_vessel_center_m=None,
                                         oracle_tension_N=sample.obs.oracle_tension_N))
        else:
            estimate = estimator(replace(obs, oracle_vessel_center_m=None))
        if not np.isfinite([estimate.tension_hat_N, estimate.tension_uncertainty_N,
                            estimate.strain_hat, estimate.slip_score, estimate.yield_score,
                            estimate.K_hat_N_per_m, estimate.stiffness_variance]).all():
            raise ValueError("Non-finite force estimate")
        nominal = getattr(getattr(estimator, "__self__", estimator), "last_nominal_tension_N", None)
        if nominal is not None:
            if not np.isfinite(nominal):
                raise ValueError("Non-finite nominal force estimate")
            nominal_squared += (float(nominal) - force)**2
            nominal_samples += 1
        regimes.add(estimate.regime.value)
        raw_squared += (abs(obs.joint_effort[2]) - force)**2
        covered += int(abs(estimate.tension_hat_N - force) <= estimate.tension_uncertainty_N)
        squared_error += (estimate.tension_hat_N - force)**2
        uncertainty += estimate.tension_uncertainty_N
        if sample.done or steps >= max_steps:
            break

        if method not in BC_METHODS:
            # The geometric task and its ablations share one reference.
            jaw = np.clip(.038 + 1.6 * (obs.jaw_pos - .16), .038, .24)
            action = np.array([0., 0., -.020 if estimate.contact_detected else 0., jaw])
        else:
            if policy is None:
                raise ValueError("A BC comparison requires a fitted policy")
            chunk = policy.predict_chunk(policy_state(obs))
            if chunk.shape[1:] != (4,):
                raise ValueError("Expected [vx, vy, vz, jaw] commands")
            action = chunk[0]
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
                extra.setdefault("rase_latch_s", obs.timestamp - start_s)
                # Unloading can continue under the QP after the initial latch.
                if cmd.qp_status == "rase_stop" and not np.any(velocity):
                    extra.setdefault("safe_freeze_s", obs.timestamp - start_s)
            if not np.isfinite([cmd.solve_time_ms, cmd.h_force, cmd.h_strain,
                                cmd.h_nogo, cmd.slack_used]).all():
                raise ValueError("Non-finite QP telemetry")
            samples = cmd.qp_samples
            if not samples and cmd.qp_status != "no_qp":
                samples = ((cmd.qp_status, cmd.solve_time_ms),)
            for status, elapsed in samples:
                if not np.isfinite(elapsed):
                    raise ValueError("Invalid solver time")
                qp_failures += int(status not in ("optimal", "rase_stop"))
                if elapsed > 0:
                    qp_times.append(elapsed)
            interventions += int(cmd.cbf_active)
            force_ticks += int(cmd.force_barrier_active)
            nogo_ticks += int(cmd.nogo_barrier_active)
            if cmd.retry_count > retries and cmd.recovery_strategy:
                strategies.append(cmd.recovery_strategy)
            retries = max(cmd.retry_count, retries)

        if np.shape(velocity) != (3,) or not np.isfinite([*velocity, jaw]).all():
            raise ValueError("Invalid velocity or jaw command")
        # Keep stepping the latched controller through its gradual release.
        sample = env.step(velocity, float(jaw))
        steps += 1
        dt = sample.obs.timestamp - obs.timestamp
        if dt <= 0:
            raise ValueError("Environment time must increase")
        if obs.visual_edge.occluded:
            blind_s += dt
        product += 0.5 * (force + sample.traction_N) * dt

    if sample.peak_traction_N is not None:
        peak = float(sample.peak_traction_N)
    if sample.force_time_product_Ns is not None:
        product = float(sample.force_time_product_Ns)
    if not np.isfinite([peak, product]).all() or min(peak, product) < 0:
        raise ValueError("Invalid cumulative traction measurement")

    permanent = bool(max_plastic >= yield_threshold)
    completed = bool(sample.done and sample.completed and (not slipped or sample.recovered)
                     and not escalated and not requires_stop
                     and not nogo and not permanent)
    recovered = completed and slipped and bool(sample.recovered)
    # Retrospective only. Separate the actual shutter interval (clipped to
    # this rollout) from blindness observed on the 100 Hz control clock.
    blackout = 0.
    if fault.visual_occlusion:
        onset = fault.occlusion_start_s
        blackout = max(0., min(fault.occlusion_duration_s, obs.timestamp - onset)
                       - max(0., start_s - onset))
    extra.update(actual_slip_occurred=slipped, slip_recovered=recovered,
                 blackout_duration_s=float(blackout), observed_blind_s=float(blind_s),
                 safe_stop_triggered=escalated, permanent_stretch=permanent, completed=completed,
                 terminal_hold=bool(sample.done and sample.completed))
    if escalated and requires_stop:
        # Scheduled injection times are used only for retrospective scoring.
        onset = (fault.occlusion_start_s if fault.visual_occlusion else
                 fault.wet_slip_time_s if fault.wet_slip else 0.)
        extra["fault_onset_s"] = onset
        if extra["rase_latch_s"] >= onset:
            extra["time_to_escalation_s"] = extra["rase_latch_s"] - onset
            if "safe_freeze_s" in extra:
                extra["time_to_safe_stop_s"] = extra["safe_freeze_s"] - onset
    if strategies:
        extra["recovery_strategies"] = ",".join(strategies)
    if nominal_samples:
        extra["nominal_force_rmse_N"] = float(np.sqrt(nominal_squared / nominal_samples))
    return EpisodeMetrics(
        method=method, seed=fault.seed, scenario=scenario, completed=completed,
        plastic_yield_violated=permanent, max_plastic_strain=max_plastic,
        peak_traction_N=peak, force_time_product_Ns=float(product), nogo_violated=nogo,
        slip_occurred=slipped, recovered=recovered, rase_escalated=escalated,
        true_positive_escalation=escalated and requires_stop,
        false_positive_escalation=escalated and not requires_stop, steps=steps,
        wall_time_s=perf_counter() - started, median_qp_ms=float(np.median(qp_times)) if qp_times else 0.,
        force_rmse_N=float(np.sqrt(squared_error / (steps + 1))),
        extra=dict(**extra, nan_count=nan_count, requires_stop=requires_stop, qp_solves=len(qp_times),
                   qp_failures=qp_failures, interventions=interventions, retries=retries,
                   force_barrier_active=force_ticks, nogo_barrier_active=nogo_ticks,
                   mean_force_uncertainty_N=uncertainty / (steps + 1),
                   regimes=",".join(sorted(regimes)), force_coverage=covered / (steps + 1),
                   raw_effort_rmse_N=float(np.sqrt(raw_squared / (steps + 1))),
                   timed_out=steps == max_steps and not sample.done))


def run_case(method: str, scenario: str, fault: FaultSpec, policy: ActionChunkedBC,
             env_factory: Callable[..., Environment], estimator_factory: Callable[..., Estimator],
             controller_factory: Callable[..., Controller | None], *, sensorless_mode="fused_sensorless",
             regrasp_mode: RegraspMode | None = None,
             registration_mode: RegistrationMode = "v4_fixed",
             recovery_selector: bool = False, retry_budget: int | None = None,
             max_steps: int = 1000, yield_threshold: float = .001) -> EpisodeMetrics:
    """Pair a fresh estimator with its instrument configuration for one rollout.

    Without a regrasp_mode the controller factory picks each method's v4 mode.
    `recovery_selector` replaces the fixed staged regrasp with the closed-loop
    choice. `retry_budget` applies to either, so give both arms of a comparison
    the same one. The default is the shared MAX_RETRIES.
    """
    if sensorless_mode not in SENSORLESS_MODES:
        raise ValueError("Only the DV5 method may enable the jaw transducer")
    if regrasp_mode is not None and (method, regrasp_mode) not in FACTORIAL_ARMS:
        raise ValueError(f"No factorial arm for {method!r} with regrasp_mode={regrasp_mode!r}")
    if registration_mode not in REGISTRATION_MODES:
        raise ValueError(f"Expected registration_mode in {REGISTRATION_MODES}")
    # Other modes need a sensor or an instrument that the v4 factories lack.
    registration = {}
    if registration_mode != "v4_fixed":
        if method not in REGISTRATION_METHODS:
            raise ValueError(f"{method!r} has no vessel barrier to register")
        registration["registration_mode"] = registration_mode
    recovery = {}
    if recovery_selector or retry_budget is not None:
        if regrasp_mode is None:
            raise ValueError("Selector and budget comparisons need an explicit regrasp_mode")
        if recovery_selector and regrasp_mode != "staged":
            raise ValueError("The recovery selector chooses among staged regrasps")
        recovery = dict(recovery_selector=recovery_selector,
                        retry_budget=MAX_RETRIES if retry_budget is None else retry_budget)
    oracle = method == "dv5_wrist_ft_cbf"
    mode = "oracle_dv5" if oracle else sensorless_mode
    estimator = estimator_factory(mode, seed=fault.seed)
    if regrasp_mode is not None:
        controller = controller_factory(method, regrasp_mode=regrasp_mode, **registration,
                                        **recovery)
    else:
        controller = (controller_factory(method, **registration)
                      if method != "unconstrained_bc" else None)
    env = env_factory(fault, oracle=oracle, **registration)
    try:
        result = run_episode(method, scenario, fault, policy, env, estimator, controller,
                             max_steps=max_steps, yield_threshold=yield_threshold, **registration)
        result.extra["perception_mode"] = mode
        result.extra["registration_mode"] = registration_mode
        if regrasp_mode is not None:
            result.extra["regrasp_mode"] = regrasp_mode
            result.extra["recovery_selector"] = recovery_selector
            result.extra["retry_budget"] = recovery.get("retry_budget", MAX_RETRIES)
        return result
    finally:
        close = getattr(env, "close", None)
        if close is not None:
            close()


def run_benchmark(env_factory: Callable[..., Environment],
                  estimator_factory: Callable[..., Estimator],
                  controller_factory: Callable[[str], Controller | None],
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


def arm_label(method: str, regrasp_mode: RegraspMode, registration_mode: str = "v4_fixed", *,
              recovery_selector: bool = False, retry_budget: int = MAX_RETRIES) -> str:
    """Name whatever departs from the default, so arms never share a key."""
    parts = [method, regrasp_mode]
    if registration_mode != "v4_fixed":
        parts.append(registration_mode)
    if recovery_selector:
        parts.append("selector")
    if retry_budget != MAX_RETRIES:
        parts.append(f"budget_{retry_budget}")
    return "/".join(parts)


def label_arms(episodes: Iterable[EpisodeMetrics]) -> list[EpisodeMetrics]:
    """Give each factorial arm its own method key, as `bench.stats` groups by method."""
    return [replace(e, method=arm_label(
        e.method, e.extra["regrasp_mode"], e.extra.get("registration_mode", "v4_fixed"),
        recovery_selector=e.extra.get("recovery_selector", False),
        retry_budget=e.extra.get("retry_budget", MAX_RETRIES))) for e in episodes]


def run_factorial(env_factory: Callable[..., Environment],
                  estimator_factory: Callable[..., Estimator],
                  controller_factory: Callable[..., Controller | None],
                  policy: ActionChunkedBC, scenarios: Iterable[tuple[str, FaultSpec]], *,
                  methods: Iterable[str] = FACTORIAL_METHODS,
                  regrasp_modes: Iterable[RegraspMode] = REGRASP_MODES,
                  sensorless_mode: str = "fused_sensorless",
                  registration_mode: RegistrationMode = "v4_fixed",
                  recovery_selector: bool = False, retry_budget: int | None = None,
                  max_steps: int = 1000, yield_threshold: float = .001) -> list[EpisodeMetrics]:
    """Cross every scenario with methods x regrasp_modes on identical fault specs.

    The controller factory takes (method, regrasp_mode=...). Each episode
    records its mode in `extra`. Use `label_arms` before tabulating.
    """
    arms = [(method, mode) for method in methods for mode in regrasp_modes]
    if not arms or not set(arms) <= set(FACTORIAL_ARMS) or len(set(arms)) != len(arms):
        raise ValueError("Expected distinct factorial methods and regrasp modes")
    # Before any episode, so a long run cannot fail on its last arm.
    if registration_mode not in REGISTRATION_MODES:
        raise ValueError(f"Expected registration_mode in {REGISTRATION_MODES}")
    if registration_mode != "v4_fixed" and not {m for m, _ in arms} <= set(REGISTRATION_METHODS):
        raise ValueError(f"Only {REGISTRATION_METHODS} have a vessel barrier to register")
    if recovery_selector and {mode for _, mode in arms} != {"staged"}:
        raise ValueError("The recovery selector chooses among staged regrasps")
    return [run_case(method, scenario, fault, policy, env_factory, estimator_factory,
                     controller_factory, sensorless_mode=sensorless_mode, regrasp_mode=mode,
                     registration_mode=registration_mode, recovery_selector=recovery_selector,
                     retry_budget=retry_budget, max_steps=max_steps, yield_threshold=yield_threshold)
            for scenario, fault in scenarios for method, mode in arms]
