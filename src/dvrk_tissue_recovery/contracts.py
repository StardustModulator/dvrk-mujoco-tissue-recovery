"""Shared pure-Python/NumPy interface contracts for dvrk-mujoco-tissue-recovery.

This module MUST NOT import mujoco. All four subsystems (sim/crtk, perception,
control, bench) share these exact types and protocols.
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
    """In-silico IEC 80601-2-77-aligned two-tier safety state."""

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
    # Optical change in spacing of two rows of edge landmarks.
    local_strain: float | None = None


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


@runtime_checkable
class CRTKJawProtocol(Protocol):
    """Exact dvrk_python child jaw/ CRTK namespace (SI units, no invented jaw force getter)."""

    def measured_js(self) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]: ...
    def measured_jp(self) -> tuple[NDArray[np.float64], float]: ...
    def measured_jf(self) -> tuple[NDArray[np.float64], float]: ...
    def setpoint_js(self) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]: ...
    def servo_jp(self, jp: float | NDArray[np.float64]) -> None: ...
    def move_jp(self, jp: float | NDArray[np.float64]) -> None: ...
    def servo_jf(self, jf: float | NDArray[np.float64]) -> None: ...
    def close(self) -> None: ...
    def open(self) -> None: ...


@runtime_checkable
class CRTKArmProtocol(Protocol):
    """Exact jhu-dvrk/dvrk-ros + dvrk_python CRTK arm protocol in SI units."""

    @property
    def jaw(self) -> CRTKJawProtocol: ...

    def operating_state(self) -> str: ...
    def enable(self, timeout: float = 0.0) -> bool: ...
    def home(self, timeout: float = 0.0) -> bool: ...
    def measured_js(self) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]: ...
    def measured_jp(self) -> tuple[NDArray[np.float64], float]: ...
    def measured_jv(self) -> tuple[NDArray[np.float64], float]: ...
    def measured_jf(self) -> tuple[NDArray[np.float64], float]: ...
    def measured_cp(self) -> tuple[NDArray[np.float64], float]: ...
    def local_measured_cp(self) -> tuple[NDArray[np.float64], float]: ...
    def measured_cf(self) -> tuple[NDArray[np.float64], float]: ...
    def setpoint_js(self) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]: ...
    def setpoint_cp(self) -> tuple[NDArray[np.float64], float]: ...
    def servo_jp(self, jp: NDArray[np.float64]) -> None: ...
    def servo_cp(self, cp: NDArray[np.float64]) -> None: ...
    def move_jp(self, jp: NDArray[np.float64]) -> None: ...
    def move_cp(self, cp: NDArray[np.float64]) -> None: ...
