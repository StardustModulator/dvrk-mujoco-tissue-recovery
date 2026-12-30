"""Shared pure-Python/NumPy interface contracts for dvrk-mujoco-tissue-recovery.

This module MUST NOT import mujoco. All four subsystems (sim/crtk, perception,
control, bench) share these types and protocols.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray


class RegimeEstimate(str, Enum):
    """Estimated tissue-grasp contact and deformation regime."""

    NO_CONTACT = "no_contact"
    ELASTIC = "elastic"
    SLIP = "slip"
    YIELD_ONSET = "yield_onset"
    OCCLUDED = "occluded"


class SafetyTier(str, Enum):
    """State of the two-tier safety supervisor (local recovery + latched protective stop)."""

    NOMINAL = "nominal"
    TIER1_RECOVERY = "tier1_recovery"
    TIER2_RASE_STOP = "tier2_rase_stop"


class RecoveryAction(str, Enum):
    """Supervisory recovery action selected by the safety state machine."""

    TRACK_POLICY = "track_policy"
    COMPLIANT_UNLOAD = "compliant_unload"
    REGRASP = "regrasp"
    RASE_STOP_RELEASE = "rase_stop_release"


@dataclass(frozen=True)
class VisualEdgeObservation:
    """Sensorless endoscopic tissue-edge / optical-flow observation."""

    timestamp: float
    edge_pos_m: NDArray[np.float64]  # shape (3,) estimated free-edge position in world frame
    edge_vel_mps: NDArray[np.float64]  # shape (3,) estimated optical-flow / edge velocity
    stretch_m: float  # estimated axial elongation relative to rest edge
    occluded: bool = False
    confidence: float = 1.0
    # Apparent local elongation from the visible edge contour.
    local_strain: float | None = None
    # The estimate can be predicted to the control clock between exposures.
    capture_timestamp_s: float | None = None


@dataclass(frozen=True)
class VesselObservation:
    """Vessel registration from endoscope pixels and the camera calibration."""

    timestamp: float
    center_m: NDArray[np.float64]  # shape (3,) estimated middle of the trunk in world frame
    std_m: float  # worst standard deviation across the trunk, never below the error floor
    confidence: float  # [0, 1], falls smoothly when the view degrades
    capture_timestamp_s: float | None = None


@dataclass(frozen=True)
class CRTKObservation:
    """Complete observation delivered to perception/control via CRTK + vision.

    Strictly sensorless by default: oracle_tension_N is None in all sensorless
    modes and is populated ONLY in the isolated da Vinci 5 / oracle ablation.
    """

    timestamp: float
    joint_pos: NDArray[np.float64]  # shape (6,) arm joints [yaw, pitch, insertion, roll, wp, wy]
    joint_vel: NDArray[np.float64]  # shape (6,)
    joint_effort: NDArray[np.float64]  # shape (6,) noisy motor-side effort (N or N*m)
    ee_pose: NDArray[np.float64]  # shape (4, 4) SE(3) homogeneous transform
    ee_vel: NDArray[np.float64]  # shape (6,) [vx, vy, vz, wx, wy, wz]
    jaw_pos: float  # scalar jaw opening angle [rad]
    jaw_vel: float  # scalar jaw angular velocity [rad/s]
    jaw_effort: float  # scalar motor-side jaw effort [N*m]
    visual_edge: VisualEdgeObservation
    oracle_tension_N: float | None = None  # ONLY used in explicit da Vinci 5 / oracle ablation
    vessel: VesselObservation | None = None  # ONLY published for registration_mode="rgb_online"
    # Simulator truth, ONLY published for registration_mode="oracle_pose".
    oracle_vessel_center_m: NDArray[np.float64] | None = None


@dataclass(frozen=True)
class EstimatorOutput:
    """Output of the sensorless multimodal slip-vs-yield estimator."""

    timestamp: float
    tension_hat_N: float
    tension_uncertainty_N: float  # conservative half-width Delta_F >= 0
    strain_hat: float  # dimensionless estimated axial strain
    slip_score: float  # [0, 1] probability / score of slip-out
    yield_score: float  # [0, 1] probability / score of plastic yield onset
    regime: RegimeEstimate
    contact_detected: bool
    K_hat_N_per_m: float = 0.0
    stiffness_variance: float = 0.0  # (N/m)^2
    motor_weight: float = 0.0
    rgb_weight: float = 0.0


@dataclass(frozen=True)
class CBFCommand:
    """Output of the cascaded ISSf-CBF-QP + two-tier safety supervisor."""

    ee_vel_cmd: NDArray[np.float64]  # shape (3,) Cartesian tip velocity command [m/s]
    jaw_pos_cmd: float  # scalar jaw angle command [rad]
    cbf_active: bool
    slack_used: float
    qp_status: str  # "optimal", "fallback_damped_backoff", "rase_stop"
    solve_time_ms: float
    h_force: float
    h_strain: float
    h_nogo: float
    safety_tier: SafetyTier
    recovery_action: RecoveryAction
    retry_count: int
    auto_resume_locked: bool
    # When supervision also probes the policy, record both solver calls.
    qp_samples: tuple[tuple[str, float], ...] = ()
    force_barrier_active: bool = False
    strain_barrier_active: bool = False
    nogo_barrier_active: bool = False
    velocity_box_active: bool = False
    # Telemetry of the closed-loop selector: the regrasp in use, or empty.
    recovery_strategy: str = ""


@dataclass(frozen=True)
class FaultSpec:
    """Deterministic fault injection specification for an evaluation episode."""

    seed: int = 0
    wet_slip: bool = False
    wet_slip_time_s: float = 0.8
    wet_slip_mu: float = 0.20
    stiffness_yield_shift: bool = False
    young_scale: float = 1.0
    yield_scale: float = 1.0
    trocar_drift: bool = False
    trocar_drift_amp_m: float = 0.010  # 5-15 mm
    trocar_drift_freq_hz: float = 0.25  # 0.2-0.3 Hz
    visual_occlusion: bool = False
    occlusion_start_s: float = 0.9
    occlusion_duration_s: float = 0.5


@dataclass
class EpisodeMetrics:
    """Ground-truth evaluation summary for one closed-loop episode."""

    method: str
    seed: int
    scenario: str
    completed: bool
    plastic_yield_violated: bool
    max_plastic_strain: float
    peak_traction_N: float
    force_time_product_Ns: float
    nogo_violated: bool
    slip_occurred: bool
    recovered: bool
    rase_escalated: bool
    true_positive_escalation: bool
    false_positive_escalation: bool
    steps: int
    wall_time_s: float
    median_qp_ms: float
    force_rmse_N: float
    extra: dict[str, float | int | bool | str] = field(default_factory=dict)


Vector = NDArray[np.float64]
Sample = tuple[Vector, float]
JointValues = tuple[Vector, Vector, Vector]
JointState = tuple[Vector, Vector, Vector, float]


@runtime_checkable
class MoveHandleProtocol(Protocol):
    """One nonblocking trajectory on the simulator clock."""

    def wait(self, is_busy: bool = False, timeout: float = 30.) -> bool: ...
    def is_busy(self) -> bool: ...


@runtime_checkable
class CRTKLocalProtocol(Protocol):
    """Tool pose relative to the arm base."""

    def measured_cp(self, extra: bool = True) -> Sample | Vector: ...


@runtime_checkable
class CRTKJawProtocol(Protocol):
    """One symmetric jaw angle in radians per blade and its conjugate effort."""

    def measured_js(self, extra: bool = True) -> JointState | JointValues: ...
    def measured_jp(self, extra: bool = True) -> Sample | Vector: ...
    def measured_jv(self, extra: bool = True) -> Sample | Vector: ...
    def measured_jf(self, extra: bool = True) -> Sample | Vector: ...
    def setpoint_js(self) -> JointState: ...
    def servo_jp(self, jp: float | Vector) -> None: ...
    def move_jp(self, jp: float | Vector) -> MoveHandleProtocol: ...
    def servo_jf(self, jf: float | Vector) -> None: ...
    def close(self) -> MoveHandleProtocol: ...
    def open(self, angle: float | None = None) -> MoveHandleProtocol: ...


@runtime_checkable
class CRTKArmProtocol(Protocol):
    """ROS-free CRTK-compatible NumPy adapter in SI units.

    Poses use 4x4 NumPy SE(3) matrices in place of PyKDL.Frame. Measurements
    include simulation seconds by default. Pass extra=False for values only.
    """

    @property
    def jaw(self) -> CRTKJawProtocol: ...

    @property
    def local(self) -> CRTKLocalProtocol: ...

    def operating_state(self) -> str: ...
    def is_homed(self) -> bool: ...
    def is_busy(self) -> bool: ...
    def enable(self, timeout: float = 0.0) -> bool: ...
    def disable(self, timeout: float = 0.0) -> bool: ...
    def home(self, timeout: float = 0.0) -> bool: ...
    def hold(self) -> bool: ...
    def free(self) -> bool: ...
    def measured_js(self, extra: bool = True) -> JointState | JointValues: ...
    def measured_jp(self, extra: bool = True) -> Sample | Vector: ...
    def measured_jv(self, extra: bool = True) -> Sample | Vector: ...
    def measured_jf(self, extra: bool = True) -> Sample | Vector: ...
    def measured_cp(self, extra: bool = True) -> Sample | Vector: ...
    def local_measured_cp(self, extra: bool = True) -> Sample | Vector: ...
    def measured_cv(self, extra: bool = True) -> Sample | Vector: ...
    def measured_cf(self, extra: bool = True) -> Sample | Vector: ...
    def setpoint_js(self) -> JointState: ...
    def setpoint_cp(self) -> Sample: ...
    def servo_jp(self, jp: Vector) -> None: ...
    def servo_cp(self, cp: Vector) -> None: ...
    def servo_cv(self, cv: Vector) -> None: ...
    def servo_cf(self, cf: Vector) -> None: ...
    def move_jp(self, jp: Vector) -> MoveHandleProtocol: ...
    def move_cp(self, cp: Vector) -> MoveHandleProtocol: ...
