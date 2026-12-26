"""Sensorless classification of a grasped strip during axial retraction."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from math import dist, hypot, isfinite, sqrt

from ..contracts import CRTKObservation, EstimatorOutput, RegimeEstimate
from .observer import CURRENT_STD_N, TRANSMISSION_UNCERTAINTY_N, GeneralizedMomentumObserver


def _visibility(obs: CRTKObservation) -> float:
    edge = obs.visual_edge
    if not edge.occluded and edge.confidence >= 0.4:
        return min(1.0, edge.confidence)
    return 0.0


class _LoadingCurve:
    """Compare a recent tangent with the initial affine RLS loading curve.

    The intercept absorbs residual motor bias. A secant through zero, useful
    for force fusion, can mask a change in the slope of a preloaded strip.
    """

    def __init__(self, yield_extension_m: float) -> None:
        # The nominal stroke only sets the scale of the fitting spans.
        self._scale = min(1.0, yield_extension_m / 0.009)
        self._samples: deque[tuple[float, float, float | None]] = deque()
        self.reset()

    def reset(self) -> None:
        self._samples.clear()
        self._start = 0.
        self._n = 0
        self._mean_x = self._mean_f = 0.
        self._xx = self._sse = 0.
        self._reference = self._reference_se = 0.
        self._window = self._last_drop = 0.
        self.softening = self.localization = 0.

    def _fit_reference(self, x: float, force: float) -> None:
        # Affine RLS in centered coordinates. The slope gain uses the
        # accumulated displacement variance, independent of the force offset.
        self._n += 1
        dx, df = x - self._mean_x, force - self._mean_f
        self._mean_x += dx / self._n
        self._mean_f += df / self._n
        if self._n == 1:
            return
        self._xx += dx * (x - self._mean_x)
        gain = (x - self._mean_x) / self._xx
        innovation = df - self._reference * dx
        self._reference += gain * innovation
        self._sse += innovation * (force - self._mean_f - self._reference * (x - self._mean_x))
        if self._n < 5 or self._reference <= 0.:
            return
        noise = sqrt(max(0., self._sse) / (self._n - 2))
        # Freeze early on a resolved ramp. Noisy currents need more travel
        # in both fits, up to the usual 5 mm reference and 6 mm local span.
        resolution_m = noise / self._reference
        span = x - self._samples[0][0]
        if span >= min(.005 * self._scale, max(.002 * self._scale, 12 * resolution_m)):
            self._reference_se = noise / sqrt(self._xx)
            self._window = min(.006 * self._scale, max(.0015 * self._scale, 20 * resolution_m))

    def update(self, stretch: float, force: float, local_extension: float | None) -> None:
        # Displacement bins exclude dwell. Ignore small edge-tracking jitter
        # and start a new fit on unloading or loss of contact.
        samples = self._samples
        if samples and stretch < samples[-1][0] - .0002:
            self.reset()
        if not samples:
            self._start = stretch
        elif stretch < samples[-1][0] + .00005:
            return
        if not self._n:
            # Track travel through cable breakaway without fitting it.
            samples.clear()
        samples.append((stretch, force, local_extension))
        if not self._window:
            if stretch - self._start >= .0015 * self._scale:
                self._fit_reference(stretch, force)
            return

        while len(samples) > 4 and stretch - samples[1][0] >= self._window:
            samples.popleft()
        if len(samples) < 4 or stretch - samples[0][0] < self._window:
            return
        mean_x = sum(x for x, _, _ in samples) / len(samples)
        mean_f = sum(f for _, f, _ in samples) / len(samples)
        xx = sum((x - mean_x)**2 for x, _, _ in samples)
        tangent = sum((x - mean_x) * (f - mean_f) for x, f, _ in samples) / xx
        sse = sum((f - mean_f - tangent * (x - mean_x))**2 for x, f, _ in samples)
        tangent_se = sqrt(sse / ((len(samples) - 2) * xx))
        drop = self._reference - tangent
        # Use the relative difference between the two slopes. Require a
        # resolved decrease on two successive advances, at any absolute load.
        score = 0.
        error = hypot(self._reference_se, tangent_se)
        if drop > 3 * error:
            score = min(1., 2 * (drop - error) / (self._reference + max(0., tangent)))
        self.softening = min(self._last_drop, score)
        self._last_drop = score

        # Independent RGB evidence when the current is too noisy to resolve
        # the tangent. The visible bite must elongate faster than the whole
        # strip over the same loading window, approaching its bulk strain.
        self.localization = 0.
        if local_extension is not None and all(local is not None for _, _, local in samples):
            local_slope = sum((x - mean_x) * local for x, _, local in samples) / xx
            if local_slope > 1.:
                self.localization = min(1., local_extension / stretch)


class _GraspTracker:
    """Fuse a supplied traction measurement with jaw and visual observations."""

    def __init__(self, rest_length_m: float, yield_strain: float) -> None:
        if rest_length_m <= 0 or yield_strain <= 0:
            raise ValueError("Expected positive rest length and yield strain")
        self.rest_length_m = rest_length_m
        self._curve = _LoadingCurve(rest_length_m * yield_strain)
        self.reset()

    def reset(self) -> None:
        self._jaw: float | None = None
        self._insertion = 0.0
        self._stretch = 0.0
        self._edge_offset = None
        self._curve.reset()
        self._recent: deque[tuple[float, float, float]] = deque()

    def _drop_score(self, time: float, stretch: float, force: float, width: float) -> float:
        # Track the peak over 60 ms, long enough to include the observer lag.
        # A commanded unloading stroke can also decrease force.
        while self._recent and time - self._recent[0][0] > 0.060:
            self._recent.popleft()
        while self._recent and self._recent[-1][2] <= force:
            self._recent.pop()
        self._recent.append((time, stretch, force))
        _, peak_x, peak = self._recent[0]
        if stretch < peak_x - 0.0002:
            return 0.0
        threshold = max(0.6, 0.35 * peak, 0.7 * width)
        return min(1.0, (peak - force) / (2 * threshold))

    def update(
        self, obs: CRTKObservation, force: float, width: float, visibility: float,
        *, use_jaw_effort: bool = True, use_vision: bool = True
    ) -> EstimatorOutput:
        edge = obs.visual_edge
        insertion = float(obs.joint_pos[2])
        if visibility:
            stretch = max(0.0, edge.stretch_m)
        elif self._jaw is not None:
            # Positive retraction decreases insertion on the inverted bench.
            stretch = max(0.0, self._stretch + self._insertion - insertion)
        else:
            stretch = 0.0

        # Detect escape through both thin and full-thickness pinches. A
        # closing command alone cannot establish a grasp.
        snap = self._jaw is not None and (
            self._jaw - obs.jaw_pos > 0.025
            or (obs.jaw_pos < 0.03 and (obs.jaw_vel < -0.5 or self._jaw - obs.jaw_pos > 0.01))
        )
        thick = obs.jaw_pos > .08
        resisted = use_jaw_effort and obs.jaw_effort < (-.003 if thick else -.00005)
        # A loaded pinch can rebound just before it collapses. Keep the
        # previous grasp while the motor still resists opening, so the
        # next sample can resolve the snap. Free opening clears history.
        loaded = self._jaw is not None and thick and resisted
        closed = obs.jaw_pos < .18 and (obs.jaw_vel < .25 or loaded)
        contact = closed and (resisted or (self._jaw is not None and thick)
                              or (stretch > .00015 and (not use_jaw_effort or not thick)))
        if self._jaw is not None and self._jaw > .08 and not thick:
            snap, contact = True, False
        if not contact:
            self.reset()
            regime = RegimeEstimate.SLIP if snap else RegimeEstimate.NO_CONTACT
            if closed and use_vision and not visibility:
                regime = RegimeEstimate.OCCLUDED
            return EstimatorOutput(obs.timestamp, force, width, 0.0, float(snap), 0.0, regime, False)

        self._jaw = obs.jaw_pos
        self._stretch = stretch
        self._insertion = insertion
        strain = stretch / self.rest_length_m
        # At camera rate the motor noise can exceed a small load. Require
        # stronger drop evidence than with synchronous, high-rate optical flow.
        sampled = not use_vision or edge.capture_timestamp_s is not None
        drop = self._drop_score(obs.timestamp, stretch, max(0., force),
                                max(width, 3.) if sampled else width)
        slip = max(float(snap), drop)
        yielding = 0.0
        if not visibility:
            # Never bridge a missing interval in a force/stretch derivative.
            self._edge_offset = None
            self._curve.reset()
            if use_vision:
                regime = RegimeEstimate.OCCLUDED
            else:
                # Deliberately disabling vision is not a camera fault.
                regime = RegimeEstimate.SLIP if slip >= .5 else RegimeEstimate.ELASTIC
        else:
            offset = obs.ee_pose[:3, :3].T @ (edge.edge_pos_m - obs.ee_pose[:3, 3])
            if self._edge_offset is None:
                self._edge_offset = offset
            # Instantaneous flow catches a fast escape. Relative travel also
            # catches slow sliding through a bite with a fixed initial offset.
            if sampled and edge.capture_timestamp_s != obs.timestamp:
                # Extrapolated flow is useful for position control but
                # contributes no independent evidence of escape.
                relative_motion = 0.
            elif sampled:
                # Axial monocular tracker cannot resolve motion normal to the
                # tissue plane. Allow for pixel quantization at 30 Hz.
                travel = abs(obs.ee_pose[2, :3] @ (offset - self._edge_offset))
                relative_speed = abs(edge.edge_vel_mps[2] - obs.ee_vel[2])
                relative_motion = max(relative_speed / .08, travel / .0016)
            else:
                travel = dist(offset, self._edge_offset)
                relative_speed = dist(edge.edge_vel_mps, obs.ee_vel[:3])
                relative_motion = max(relative_speed / .01, travel / .001)
            slip = max(slip, min(1.0, 0.5 * visibility * relative_motion))
            if slip >= 0.5:
                regime = RegimeEstimate.SLIP
                self._curve.reset()
            else:
                if not sampled or edge.capture_timestamp_s == obs.timestamp:
                    local = edge.local_strain
                    # Put both dimensionless strains on the same length scale.
                    local_extension = None if local is None else local * self.rest_length_m
                    self._curve.update(stretch, force, local_extension)
                    # Retain the gross visual distortion warning only on
                    # measured contours, never on extrapolated positions.
                    if local is not None and local >= .59:
                        self._curve.localization = 1.
                yielding = max(self._curve.softening, self._curve.localization) * visibility
                # A fresh pinch or static hold has no resolved loading slope.
                # Retain the intact-grasp classification until evidence arrives.
                regime = RegimeEstimate.YIELD_ONSET if yielding >= 0.7 else RegimeEstimate.ELASTIC
        return EstimatorOutput(obs.timestamp, force, width, strain, slip, yielding, regime, True)


class RecursiveLeastSquares:
    """Scalar forgetting-factor RLS for axial secant stiffness F = K x.

    P is the posterior stiffness variance in (N/m)^2. Forget only on
    independent, sufficiently excited observations, never a cached frame.
    """

    INITIAL_VARIANCE = 50.**2

    def __init__(self, initial_stiffness: float = 155., forgetting_factor: float = .96):
        if not .95 <= forgetting_factor <= .995:
            raise ValueError("Expected a forgetting factor in [0.95, 0.995]")
        if not isfinite(initial_stiffness) or initial_stiffness <= 0:
            raise ValueError("Expected positive finite initial stiffness")
        self.initial_stiffness = initial_stiffness
        self.forgetting_factor = forgetting_factor
        self.reset()

    def reset(self) -> None:
        self.K_hat = self.initial_stiffness
        self.P = self.INITIAL_VARIANCE
        self.bias_sensitivity_per_m = 0.
        self._innovations: deque[float] = deque(maxlen=4)
        self.mismatch_N = 0.

    def update(self, stretch_m: float, force_N: float, variance_N2: float) -> None:
        if not all(map(isfinite, (stretch_m, force_N, variance_N2))) or variance_N2 <= 0:
            raise ValueError("Expected finite measurements and positive force variance")
        if stretch_m < .001:
            return
        predicted = self.P / self.forgetting_factor
        innovation = force_N - self.K_hat * stretch_m
        # A sustained same-sign error indicates a material change. Reopen
        # the covariance by the full unresolved secant error in stiffness
        # units. The measurement variance already damps the resulting gain.
        self._innovations.append(innovation)
        self.mismatch_N = abs(sum(self._innovations)) / self._innovations.maxlen
        if (len(self._innovations) == self._innovations.maxlen and self.mismatch_N > .50
                and all(error * innovation > 0 for error in self._innovations)):
            predicted = max(predicted, (self.mismatch_N / stretch_m)**2)
            self._innovations.clear()
        gain = predicted * stretch_m / (variance_N2 + predicted * stretch_m**2)
        self.K_hat = max(1., self.K_hat + gain * innovation)
        # Propagate a common 1 N offset through the same realized gains.
        self.bias_sensitivity_per_m += gain * (1. - stretch_m * self.bias_sensitivity_per_m)
        self.P = (1. - gain * stretch_m) * predicted


class SensorlessMultimodalEstimator:
    """One estimator for all traction ablations on time-ordered CRTK samples.

    Single-channel runs use the unloaded stiffness prior. Pairing RGB with
    either motor effort or the explicit jaw transducer enables online RLS.
    """

    def __init__(
        self,
        *,
        rest_length_m: float = 0.036,
        yield_strain: float = 0.25,
        observer: GeneralizedMomentumObserver | None = None,
        mode: str = "fused_sensorless",
        initial_stiffness: float = 155.,
        forgetting_factor: float = .96,
        seed: int = 0,
    ) -> None:
        if mode not in ("motor_only", "rgb_only", "fused_sensorless", "oracle_dv5"):
            raise ValueError(f"Unknown perception mode {mode!r}")
        self.mode = mode
        self.observer = observer if observer is not None else GeneralizedMomentumObserver()
        self._tracker = _GraspTracker(rest_length_m, yield_strain)
        self.rls = RecursiveLeastSquares(initial_stiffness, forgetting_factor)
        self._oracle = None
        if mode == "oracle_dv5":
            from .oracle import SensorizedJawOracleEstimator

            self._oracle = SensorizedJawOracleEstimator(
                rest_length_m=rest_length_m, yield_strain=yield_strain,
                noise_std_N=.01, uncertainty_N=.02, seed=seed)
        self.reset()

    def reset(self) -> None:
        self.observer.reset()
        self._tracker.reset()
        self.rls.reset()
        self._last_frame = None
        self._last_motion: float | None = None
        self._efforts: deque[tuple[float, float, float]] = deque()
        self._started = False
        self._visible = False
        if self._oracle is not None:
            self._oracle.reset()

    @property
    def last_nominal_tension_N(self) -> float:
        """Causal motor baseline before bias correction or RGB fusion."""
        if self.mode in ("rgb_only", "oracle_dv5"):
            return 0.
        return self.observer.last_nominal_tension_N

    def update(self, obs: CRTKObservation) -> EstimatorOutput:
        edge = obs.visual_edge
        visibility = 0. if self.mode == "motor_only" else _visibility(obs)
        first = not self._started
        continuous = self._visible
        self._started = True
        self._visible = bool(visibility)
        capture = edge.capture_timestamp_s if edge.capture_timestamp_s is not None else edge.timestamp
        fresh = capture != self._last_frame
        self._last_frame = capture
        if self._oracle is not None:
            result = self._oracle.update(obs)
            if fresh and continuous and result.regime == RegimeEstimate.ELASTIC:
                # Pixel uncertainty dominates the instrument noise in F = K x.
                variance = result.tension_uncertainty_N**2 + (.00035 * self.rls.K_hat)**2
                self.rls.update(edge.stretch_m, result.tension_hat_N, variance)
            return replace(result, K_hat_N_per_m=self.rls.K_hat, stiffness_variance=self.rls.P)

        motor_width = 0.
        if self.mode != "rgb_only":
            _, motor_width = self.observer.update(obs)
            # Preserve the sign for tangent fits and RLS even at zero load.
            signed = self.observer.signed_tension_N
            if self.mode == "motor_only" or edge.capture_timestamp_s is not None:
                # Align about one exposure of motor samples to the latest
                # insertion before comparing forces or fitting a new secant.
                # Isolated current spikes otherwise mimic abrupt slip.
                now, radius = obs.timestamp, obs.joint_pos[2]
                while self._efforts and now - self._efforts[0][0] >= .030 - 1e-9:
                    self._efforts.popleft()
                self._efforts.append((now, radius, signed))
                signed = sum(f + self.rls.K_hat * (r - radius)
                             for _, r, f in self._efforts) / len(self._efforts)
        else:
            signed = self.rls.K_hat * obs.visual_edge.stretch_m if visibility else 0.
        result = self._tracker.update(obs, signed, motor_width, visibility,
                                      use_jaw_effort=self.mode != "rgb_only",
                                      use_vision=self.mode != "motor_only")
        if not result.contact_detected:
            self._efforts.clear()
            self._last_motion = None
        elif abs(obs.joint_vel[2]) > .001:
            self._last_motion = obs.timestamp
        # Rectify after the same signed time average used for fusion.
        motor = max(0., signed) if result.contact_detected else 0.
        if self.mode == "motor_only":
            return replace(result, tension_hat_N=motor, motor_weight=1.,
                           K_hat_N_per_m=self.rls.K_hat, stiffness_variance=self.rls.P)
        if not visibility:
            # Do not extrapolate an optical force through missing images.
            if self.mode == "rgb_only":
                return replace(result, tension_hat_N=0., tension_uncertainty_N=3.5,
                               K_hat_N_per_m=self.rls.K_hat, stiffness_variance=self.rls.P)
            return replace(result, tension_hat_N=motor, tension_uncertainty_N=hypot(motor_width, .15),
                           K_hat_N_per_m=self.rls.K_hat, stiffness_variance=self.rls.P,
                           motor_weight=1.)

        x = max(0., edge.stretch_m)
        if (self.mode == "fused_sensorless" and fresh and continuous
                and result.contact_detected and result.regime == RegimeEstimate.ELASTIC):
            # After a stroke, successive frames share a static friction
            # offset. Reduce their information over several camera frames
            # without discarding a sustained change in measured effort.
            hold = 0. if self._last_motion is None else obs.timestamp - self._last_motion
            variance = max(.01, motor_width / 2)**2 * (1. + min(5., hold / .05)**2)
            self.rls.update(x, signed, variance)

        # Combine inverse variances, including uncertainty in K and a model
        # discrepancy floor for the changing shape of the loaded flap.
        optical = self.rls.K_hat * x
        # Geometric nonlinearity grows with elongation. Ramp its relative
        # allowance up to the long-stroke calibration (17% at 10 mm).
        # Pixel error, stiffness covariance and innovations remain separate.
        shape_error = .17 * optical * min(1., x / .010)
        rgb_width = hypot(.10 + shape_error, x * sqrt(self.rls.P),
                          .00035 * self.rls.K_hat, self.rls.mismatch_N) / visibility
        if self.mode == "rgb_only":
            weight = 0.
        elif not continuous and abs(obs.joint_vel[2]) > .001:
            # Avoid pairing an uninitialized flow estimate with moving effort.
            weight = 1.
        else:
            if first:
                motor_width = 2.5 * CURRENT_STD_N  # a single, unfiltered current sample
                rgb_width = max(.28, rgb_width)
            weight = min(.65, rgb_width**2 / (rgb_width**2 + motor_width**2))
        force = max(0., optical + weight * (signed - optical))
        width = hypot((1 - weight) * rgb_width, weight * motor_width)
        if not result.contact_detected:
            force = 0.
        elif self.mode == "fused_sensorless":
            # During loading the last fitted secant can lag a material change.
            # Reserve one current-noise SD at half a pixel/frame (~8 mm/s),
            # shrinking the allowance as the fit resolves or motion stops.
            motion = min(1., abs(obs.joint_vel[2]) / .008)
            unresolved = min(1., self.rls.P / self.rls.INITIAL_VARIANCE)
            # The fitted optical stiffness shares the motor's systematic
            # offset. Include its covariance with the direct motor reading,
            # whose own mismatch variance is already in motor_width.
            shared = (1 - weight) * x * self.rls.bias_sensitivity_per_m
            correlated = TRANSMISSION_UNCERTAINTY_N * sqrt(shared * (shared + 2 * weight))
            width = hypot(width, (1 - weight) * CURRENT_STD_N * motion * unresolved, correlated)
        return replace(result, tension_hat_N=force, tension_uncertainty_N=width,
                       K_hat_N_per_m=self.rls.K_hat, stiffness_variance=self.rls.P,
                       motor_weight=weight, rgb_weight=1 - weight)

    __call__ = update
