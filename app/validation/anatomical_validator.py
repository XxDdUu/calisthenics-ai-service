"""
Independent Anatomical Keypoint Validation Module for Calisthenics & Planche Pose Estimation.

Validates COCO-17 keypoint predictions for:
- Shoulder -> Elbow -> Wrist connectivity.
- Hip -> Knee -> Ankle connectivity.
- Anatomical segment length & ratio consistency relative to torso scale.
- Keypoint detection confidence & missing wrists/ankles.
- Temporal consistency across consecutive frames.
- Suspicious Knee/Elbow and Ankle/Wrist swapping or coordinate collapse.

Strict Invariants:
- NEVER blindly swaps keypoint coordinates based on position rules.
- NEVER invents or fabricates missing keypoint coordinates.
- Preserves original keypoint (x, y), confidence, and visibility values unchanged.
- Marks unreliable or suspicious predictions explicitly as UNCERTAIN.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
from pydantic import BaseModel, Field

from app.pose.yolo_pose import COCO_KEYPOINTS
from app.schemas.analysis import KeypointData, PoseKeypoints


class JointReliability(str, Enum):
    RELIABLE = "RELIABLE"
    UNCERTAIN = "UNCERTAIN"
    MISSING = "MISSING"


class ValidationIssue(BaseModel):
    code: str = Field(..., description="Stable diagnostic code (e.g. KNEE_ELBOW_SWAP, MISSING_WRIST)")
    severity: str = Field(..., description="LOW, MEDIUM, or HIGH")
    joints: List[str] = Field(default_factory=list, description="Involved COCO keypoint names")
    message: str = Field(..., description="Human-readable explanation")
    measured_value: Optional[float] = Field(None, description="Measured ratio or normalized distance")


class JointValidationStatus(BaseModel):
    name: str = Field(..., description="COCO keypoint name")
    x: float = Field(..., description="Preserved X coordinate (unmodified)")
    y: float = Field(..., description="Preserved Y coordinate (unmodified)")
    confidence: float = Field(..., description="Preserved confidence score [0.0, 1.0]")
    visible: bool = Field(..., description="Preserved visibility flag")
    reliability: JointReliability = Field(..., description="RELIABLE, UNCERTAIN, or MISSING")
    reasons: List[str] = Field(default_factory=list, description="Reasons if UNCERTAIN or MISSING")


class AnatomicalValidationResult(BaseModel):
    is_valid: bool = Field(..., description="True when no high-severity swap or critical chain failure exists")
    is_uncertain: bool = Field(..., description="True when one or more core joints are marked UNCERTAIN")
    uncertainty_score: float = Field(..., description="Normalized pose uncertainty score in [0.0, 1.0]")
    torso_scale_px: Optional[float] = Field(None, description="Reference torso length in pixels if measurable")

    arm_chain_valid: Dict[str, bool] = Field(default_factory=dict, description="Per-side Shoulder->Elbow->Wrist validity")
    leg_chain_valid: Dict[str, bool] = Field(default_factory=dict, description="Per-side Hip->Knee->Ankle validity")
    temporal_consistent: bool = Field(True, description="False when sudden jumps or temporal swaps occur")

    knee_elbow_swap_detected: bool = Field(False, description="True if Knee/Elbow swap or collapse is suspected")
    ankle_wrist_swap_detected: bool = Field(False, description="True if Ankle/Wrist swap or collapse is suspected")
    missing_wrist_detected: bool = Field(False, description="True if support wrist(s) are missing")
    missing_ankle_detected: bool = Field(False, description="True if ankle(s) are missing")

    uncertain_joints: List[str] = Field(default_factory=list, description="Joints marked UNCERTAIN")
    missing_keypoints: List[str] = Field(default_factory=list, description="Core limb joints marked MISSING")
    joint_statuses: Dict[str, JointValidationStatus] = Field(default_factory=dict)
    issues: List[ValidationIssue] = Field(default_factory=list)

    def to_summary_dict(self) -> Dict[str, Any]:
        """Compact JSON-ready summary suitable for debug_info and video telemetry."""
        return {
            "is_valid": self.is_valid,
            "is_uncertain": self.is_uncertain,
            "uncertainty_score": round(self.uncertainty_score, 3),
            "arm_chain_valid": self.arm_chain_valid,
            "leg_chain_valid": self.leg_chain_valid,
            "temporal_consistent": self.temporal_consistent,
            "knee_elbow_swap_detected": self.knee_elbow_swap_detected,
            "ankle_wrist_swap_detected": self.ankle_wrist_swap_detected,
            "missing_wrist_detected": self.missing_wrist_detected,
            "missing_ankle_detected": self.missing_ankle_detected,
            "uncertain_joints": list(self.uncertain_joints),
            "missing_keypoints": list(self.missing_keypoints),
            "issue_codes": [iss.code for iss in self.issues],
        }


CORE_LIMB_JOINTS: Tuple[str, ...] = (
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

KeypointInput = Union[PoseKeypoints, Dict[str, KeypointData], np.ndarray]


def _dist(a: KeypointData, b: KeypointData) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _point_to_segment_dist(p: KeypointData, a: KeypointData, b: KeypointData) -> Tuple[float, float]:
    """Return `(perpendicular_distance, projection_t)` from point `p` onto segment `a -> b`."""
    dx = b.x - a.x
    dy = b.y - a.y
    len_sq = dx * dx + dy * dy
    if len_sq <= 1e-6:
        return _dist(p, a), 0.0
    t = ((p.x - a.x) * dx + (p.y - a.y) * dy) / len_sq
    t_clamped = max(0.0, min(1.0, t))
    proj_x = a.x + t_clamped * dx
    proj_y = a.y + t_clamped * dy
    return math.hypot(p.x - proj_x, p.y - proj_y), t


class AnatomicalValidator:
    """
    Stateless anatomical validator for single frames or frame pairs.
    Does not modify input keypoints under any circumstances.
    """

    def __init__(
        self,
        conf_threshold: float = 0.25,
        reliable_conf_threshold: float = 0.45,
        min_torso_px: float = 25.0,
        max_temporal_jump_torso_ratio: float = 0.65,
    ):
        self.conf_threshold = conf_threshold
        self.reliable_conf_threshold = reliable_conf_threshold
        self.min_torso_px = min_torso_px
        self.max_temporal_jump_torso_ratio = max_temporal_jump_torso_ratio

    def _coerce_keypoints(self, raw: Optional[KeypointInput]) -> Dict[str, KeypointData]:
        """Convert supported input into a fresh read-only mapping of `KeypointData`."""
        if raw is None:
            return {}
        if isinstance(raw, PoseKeypoints):
            src = raw.keypoints
            return {
                k: KeypointData(
                    x=float(v.x),
                    y=float(v.y),
                    confidence=float(v.confidence),
                    name=v.name or k,
                    visible=bool(v.visible),
                )
                for k, v in src.items()
            }
        if isinstance(raw, dict):
            return {
                k: KeypointData(
                    x=float(v.x),
                    y=float(v.y),
                    confidence=float(v.confidence),
                    name=v.name or k,
                    visible=bool(v.visible),
                )
                for k, v in raw.items()
                if v is not None
            }
        if isinstance(raw, np.ndarray):
            if raw.ndim != 2 or raw.shape[0] < 17 or raw.shape[1] < 2:
                return {}
            out: Dict[str, KeypointData] = {}
            for idx, name in enumerate(COCO_KEYPOINTS):
                x = float(raw[idx, 0])
                y = float(raw[idx, 1])
                c = float(raw[idx, 2]) if raw.shape[1] >= 3 else 1.0
                out[name] = KeypointData(
                    x=x,
                    y=y,
                    confidence=c,
                    name=name,
                    visible=bool(math.isfinite(x) and math.isfinite(y) and c >= self.conf_threshold),
                )
            return out
        return {}

    def _is_present(self, kp: Optional[KeypointData]) -> bool:
        if kp is None:
            return False
        if not (math.isfinite(kp.x) and math.isfinite(kp.y) and math.isfinite(kp.confidence)):
            return False
        return bool(kp.visible and kp.confidence >= self.conf_threshold)

    def _estimate_torso_scale(self, kps: Dict[str, KeypointData]) -> Optional[float]:
        """Estimate torso reference length in pixels without inventing landmarks."""
        candidates: List[float] = []
        for side in ("left", "right"):
            sh = kps.get(f"{side}_shoulder")
            hp = kps.get(f"{side}_hip")
            if self._is_present(sh) and self._is_present(hp):
                assert sh is not None and hp is not None
                d = _dist(sh, hp)
                if d >= self.min_torso_px:
                    candidates.append(d)

        if candidates:
            return float(max(candidates))

        # Cross-side fallback if one shoulder and opposite hip are visible in profile view
        for sh_name in ("left_shoulder", "right_shoulder"):
            for hp_name in ("left_hip", "right_hip"):
                sh = kps.get(sh_name)
                hp = kps.get(hp_name)
                if self._is_present(sh) and self._is_present(hp):
                    assert sh is not None and hp is not None
                    d = _dist(sh, hp)
                    if d >= self.min_torso_px:
                        candidates.append(d)
        return float(max(candidates)) if candidates else None

    def validate_frame(
        self,
        keypoints: Optional[KeypointInput],
        previous_keypoints: Optional[KeypointInput] = None,
        side_view: bool = True,
        frame_gap: int = 1,
    ) -> AnatomicalValidationResult:
        """
        Validate a single frame's COCO-17 keypoints (optionally with consecutive previous frame).
        Preserves all input coordinates, confidences, and visibility flags.
        """
        kps = self._coerce_keypoints(keypoints)
        prev_kps = self._coerce_keypoints(previous_keypoints) if previous_keypoints is not None else {}

        issues: List[ValidationIssue] = []
        uncertain_reasons: Dict[str, List[str]] = {j: [] for j in CORE_LIMB_JOINTS}
        missing_set: Set[str] = set()

        def mark_uncertain(joint_name: str, reason: str) -> None:
            if joint_name in uncertain_reasons and reason not in uncertain_reasons[joint_name]:
                uncertain_reasons[joint_name].append(reason)

        # ------------------------------------------------------------------
        # 1. Confidence & Presence Check
        # ------------------------------------------------------------------
        for j_name in CORE_LIMB_JOINTS:
            kp = kps.get(j_name)
            if not self._is_present(kp):
                missing_set.add(j_name)
            else:
                assert kp is not None
                if kp.confidence < self.reliable_conf_threshold:
                    mark_uncertain(j_name, f"low_confidence({kp.confidence:.2f})")

        # Explicit missing wrist / missing ankle detection
        l_wr_ok = "left_wrist" not in missing_set
        r_wr_ok = "right_wrist" not in missing_set
        l_an_ok = "left_ankle" not in missing_set
        r_an_ok = "right_ankle" not in missing_set

        missing_wrist_detected = False
        if not l_wr_ok and not r_wr_ok:
            missing_wrist_detected = True
            issues.append(
                ValidationIssue(
                    code="MISSING_WRIST",
                    severity="HIGH",
                    joints=["left_wrist", "right_wrist"],
                    message="Both wrists are missing or below confidence threshold; support base is unanchored.",
                )
            )
        elif not side_view:
            for side, wr_ok in (("left", l_wr_ok), ("right", r_wr_ok)):
                if not wr_ok and (f"{side}_shoulder" not in missing_set or f"{side}_elbow" not in missing_set):
                    missing_wrist_detected = True
                    issues.append(
                        ValidationIssue(
                            code="MISSING_WRIST",
                            severity="MEDIUM",
                            joints=[f"{side}_wrist"],
                            message=f"{side.capitalize()} wrist is missing while proximal {side} arm is visible.",
                        )
                    )

        missing_ankle_detected = False
        if not l_an_ok and not r_an_ok:
            missing_ankle_detected = True
            issues.append(
                ValidationIssue(
                    code="MISSING_ANKLE",
                    severity="MEDIUM",
                    joints=["left_ankle", "right_ankle"],
                    message="Both ankles are missing or below confidence threshold.",
                )
            )
        elif not side_view:
            for side, an_ok in (("left", l_an_ok), ("right", r_an_ok)):
                if not an_ok and (f"{side}_hip" not in missing_set or f"{side}_knee" not in missing_set):
                    missing_ankle_detected = True
                    issues.append(
                        ValidationIssue(
                            code="MISSING_ANKLE",
                            severity="LOW",
                            joints=[f"{side}_ankle"],
                            message=f"{side.capitalize()} ankle is missing while proximal {side} leg is visible.",
                        )
                    )

        torso_px = self._estimate_torso_scale(kps)

        # ------------------------------------------------------------------
        # 2. Connectivity & Segment Consistency:
        #    Shoulder -> Elbow -> Wrist  &  Hip -> Knee -> Ankle
        # ------------------------------------------------------------------
        arm_chain_valid: Dict[str, bool] = {}
        leg_chain_valid: Dict[str, bool] = {}

        min_upper_ratio = 0.28 if side_view else 0.18
        max_upper_ratio = 1.35
        min_forearm_ratio = 0.25 if side_view else 0.18
        max_forearm_ratio = 1.35

        min_thigh_ratio = 0.35 if side_view else 0.22
        max_thigh_ratio = 1.65
        min_shank_ratio = 0.30 if side_view else 0.20
        max_shank_ratio = 1.65

        for side in ("left", "right"):
            sh = kps.get(f"{side}_shoulder")
            el = kps.get(f"{side}_elbow")
            wr = kps.get(f"{side}_wrist")

            sh_ok = self._is_present(sh)
            el_ok = self._is_present(el)
            wr_ok = self._is_present(wr)

            side_arm_ok = sh_ok and el_ok and wr_ok
            if sh_ok and wr_ok and not el_ok:
                issues.append(
                    ValidationIssue(
                        code="ARM_CHAIN_DISCONNECTED",
                        severity="MEDIUM",
                        joints=[f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist"],
                        message=f"{side.capitalize()} arm chain disconnected: shoulder and wrist visible, elbow missing.",
                    )
                )
                mark_uncertain(f"{side}_wrist", "disconnected_missing_elbow")

            if sh_ok and el_ok and torso_px is not None:
                assert sh is not None and el is not None
                upper_ratio = _dist(sh, el) / torso_px
                if upper_ratio < min_upper_ratio or upper_ratio > max_upper_ratio:
                    side_arm_ok = False
                    mark_uncertain(f"{side}_elbow", f"abnormal_upper_arm_ratio({upper_ratio:.2f})")
                    issues.append(
                        ValidationIssue(
                            code="ABNORMAL_ARM_SEGMENT",
                            severity="MEDIUM",
                            joints=[f"{side}_shoulder", f"{side}_elbow"],
                            message=(
                                f"{side.capitalize()} upper-arm length ratio ({upper_ratio:.2f}x torso) "
                                f"outside plausible bounds [{min_upper_ratio:.2f}, {max_upper_ratio:.2f}]."
                            ),
                            measured_value=round(upper_ratio, 3),
                        )
                    )

            if el_ok and wr_ok and torso_px is not None:
                assert el is not None and wr is not None
                forearm_ratio = _dist(el, wr) / torso_px
                if forearm_ratio < min_forearm_ratio or forearm_ratio > max_forearm_ratio:
                    side_arm_ok = False
                    mark_uncertain(f"{side}_elbow", f"abnormal_forearm_ratio({forearm_ratio:.2f})")
                    mark_uncertain(f"{side}_wrist", f"abnormal_forearm_ratio({forearm_ratio:.2f})")
                    issues.append(
                        ValidationIssue(
                            code="ABNORMAL_ARM_SEGMENT",
                            severity="MEDIUM",
                            joints=[f"{side}_elbow", f"{side}_wrist"],
                            message=(
                                f"{side.capitalize()} forearm length ratio ({forearm_ratio:.2f}x torso) "
                                f"outside plausible bounds [{min_forearm_ratio:.2f}, {max_forearm_ratio:.2f}]."
                            ),
                            measured_value=round(forearm_ratio, 3),
                        )
                    )

            if sh_ok and el_ok and wr_ok:
                assert sh is not None and el is not None and wr is not None
                u_len = _dist(sh, el)
                f_len = _dist(el, wr)
                if u_len > 5.0:
                    fa_ua_ratio = f_len / u_len
                    if fa_ua_ratio < 0.35 or fa_ua_ratio > 2.60:
                        side_arm_ok = False
                        mark_uncertain(f"{side}_elbow", f"forearm_upper_arm_imbalance({fa_ua_ratio:.2f})")
                        mark_uncertain(f"{side}_wrist", f"forearm_upper_arm_imbalance({fa_ua_ratio:.2f})")

            arm_chain_valid[side] = side_arm_ok

            # Leg connectivity & segment checks
            hp = kps.get(f"{side}_hip")
            kn = kps.get(f"{side}_knee")
            an = kps.get(f"{side}_ankle")

            hp_ok = self._is_present(hp)
            kn_ok = self._is_present(kn)
            an_ok = self._is_present(an)

            side_leg_ok = hp_ok and kn_ok and an_ok
            if hp_ok and an_ok and not kn_ok:
                issues.append(
                    ValidationIssue(
                        code="LEG_CHAIN_DISCONNECTED",
                        severity="MEDIUM",
                        joints=[f"{side}_hip", f"{side}_knee", f"{side}_ankle"],
                        message=f"{side.capitalize()} leg chain disconnected: hip and ankle visible, knee missing.",
                    )
                )
                mark_uncertain(f"{side}_ankle", "disconnected_missing_knee")

            if hp_ok and kn_ok and torso_px is not None:
                assert hp is not None and kn is not None
                thigh_ratio = _dist(hp, kn) / torso_px
                if thigh_ratio < min_thigh_ratio or thigh_ratio > max_thigh_ratio:
                    side_leg_ok = False
                    mark_uncertain(f"{side}_knee", f"abnormal_thigh_ratio({thigh_ratio:.2f})")
                    issues.append(
                        ValidationIssue(
                            code="ABNORMAL_LEG_SEGMENT",
                            severity="MEDIUM",
                            joints=[f"{side}_hip", f"{side}_knee"],
                            message=(
                                f"{side.capitalize()} thigh length ratio ({thigh_ratio:.2f}x torso) "
                                f"outside plausible bounds [{min_thigh_ratio:.2f}, {max_thigh_ratio:.2f}]."
                            ),
                            measured_value=round(thigh_ratio, 3),
                        )
                    )

            if kn_ok and an_ok and torso_px is not None:
                assert kn is not None and an is not None
                shank_ratio = _dist(kn, an) / torso_px
                if shank_ratio < min_shank_ratio or shank_ratio > max_shank_ratio:
                    side_leg_ok = False
                    mark_uncertain(f"{side}_knee", f"abnormal_shank_ratio({shank_ratio:.2f})")
                    mark_uncertain(f"{side}_ankle", f"abnormal_shank_ratio({shank_ratio:.2f})")
                    issues.append(
                        ValidationIssue(
                            code="ABNORMAL_LEG_SEGMENT",
                            severity="MEDIUM",
                            joints=[f"{side}_knee", f"{side}_ankle"],
                            message=(
                                f"{side.capitalize()} shank length ratio ({shank_ratio:.2f}x torso) "
                                f"outside plausible bounds [{min_shank_ratio:.2f}, {max_shank_ratio:.2f}]."
                            ),
                            measured_value=round(shank_ratio, 3),
                        )
                    )

            if hp_ok and kn_ok and an_ok:
                assert hp is not None and kn is not None and an is not None
                t_len = _dist(hp, kn)
                s_len = _dist(kn, an)
                if t_len > 5.0:
                    sk_th_ratio = s_len / t_len
                    if sk_th_ratio < 0.38 or sk_th_ratio > 2.45:
                        side_leg_ok = False
                        mark_uncertain(f"{side}_knee", f"shank_thigh_imbalance({sk_th_ratio:.2f})")
                        mark_uncertain(f"{side}_ankle", f"shank_thigh_imbalance({sk_th_ratio:.2f})")

            leg_chain_valid[side] = side_leg_ok

        # ------------------------------------------------------------------
        # 3. Suspicious Knee / Elbow Swapping & Collapse Detection
        # ------------------------------------------------------------------
        knee_elbow_swap_detected = False
        scale_ref = torso_px if torso_px is not None else 100.0

        for arm_side in ("left", "right"):
            sh = kps.get(f"{arm_side}_shoulder")
            el = kps.get(f"{arm_side}_elbow")
            wr = kps.get(f"{arm_side}_wrist")
            if not self._is_present(el):
                continue
            assert el is not None

            # Compare against same-side knee (and cross-side knee in profile view)
            knee_sides = ("left", "right") if side_view else (arm_side,)
            for leg_side in knee_sides:
                hp = kps.get(f"{leg_side}_hip")
                kn = kps.get(f"{leg_side}_knee")
                an = kps.get(f"{leg_side}_ankle")
                if not self._is_present(kn):
                    continue
                assert kn is not None

                ke_dist_norm = _dist(kn, el) / scale_ref

                # (3a) Cross-chain swap check: does swapping knee & elbow dramatically restore
                #      broken arm + leg segment lengths?
                if self._is_present(sh) and self._is_present(hp):
                    assert sh is not None and hp is not None
                    direct_cost = _dist(sh, el) + _dist(hp, kn)
                    swapped_cost = _dist(sh, kn) + _dist(hp, el)
                    if self._is_present(wr):
                        assert wr is not None
                        direct_cost += _dist(el, wr)
                        swapped_cost += _dist(kn, wr)
                    if self._is_present(an):
                        assert an is not None
                        direct_cost += _dist(kn, an)
                        swapped_cost += _dist(el, an)

                    arm_stretched = _dist(sh, el) > 1.15 * scale_ref or (
                        self._is_present(wr) and _dist(el, wr) > 1.15 * scale_ref  # type: ignore[arg-type]
                    )
                    leg_stretched = _dist(hp, kn) > 1.35 * scale_ref or (
                        self._is_present(an) and _dist(kn, an) > 1.35 * scale_ref  # type: ignore[arg-type]
                    )
                    if direct_cost > 1e-3 and swapped_cost < 0.72 * direct_cost and (arm_stretched or leg_stretched):
                        knee_elbow_swap_detected = True
                        mark_uncertain(f"{arm_side}_elbow", "knee_elbow_cross_chain_swap")
                        mark_uncertain(f"{leg_side}_knee", "knee_elbow_cross_chain_swap")
                        issues.append(
                            ValidationIssue(
                                code="KNEE_ELBOW_SWAP",
                                severity="HIGH",
                                joints=[f"{leg_side}_knee", f"{arm_side}_elbow"],
                                message=(
                                    f"Suspected Knee/Elbow swap between {leg_side}_knee and {arm_side}_elbow "
                                    f"(swapped chain length is {(1.0 - swapped_cost / direct_cost) * 100:.0f}% shorter)."
                                ),
                                measured_value=round(swapped_cost / direct_cost, 3),
                            )
                        )
                        continue

                # (3b) Knee snapped directly onto the Shoulder->Wrist support vector while leg segment is distorted
                if self._is_present(sh) and self._is_present(wr) and self._is_present(hp):
                    assert sh is not None and wr is not None and hp is not None
                    perp_d, proj_t = _point_to_segment_dist(kn, sh, wr)
                    thigh_r = _dist(hp, kn) / scale_ref
                    if (
                        0.15 <= proj_t <= 0.85
                        and (perp_d / scale_ref) < 0.08
                        and (ke_dist_norm < 0.14 or thigh_r < 0.35 or thigh_r > 1.45)
                    ):
                        knee_elbow_swap_detected = True
                        mark_uncertain(f"{leg_side}_knee", "knee_locked_onto_support_arm")
                        mark_uncertain(f"{arm_side}_elbow", "knee_elbow_coincident_on_arm")
                        issues.append(
                            ValidationIssue(
                                code="KNEE_ELBOW_COLLAPSE",
                                severity="HIGH",
                                joints=[f"{leg_side}_knee", f"{arm_side}_elbow"],
                                message=(
                                    f"{leg_side}_knee collapsed onto {arm_side} support arm axis "
                                    f"(dist_to_arm={perp_d / scale_ref:.2f}x torso)."
                                ),
                                measured_value=round(ke_dist_norm, 3),
                            )
                        )
                        continue

                # (3c) Exact coordinate collapse between knee and elbow
                if ke_dist_norm < 0.08 or (
                    ke_dist_norm < 0.14
                    and (
                        not arm_chain_valid.get(arm_side, False)
                        or not leg_chain_valid.get(leg_side, False)
                        or min(kn.confidence, el.confidence) < 0.55
                    )
                ):
                    knee_elbow_swap_detected = True
                    mark_uncertain(f"{leg_side}_knee", f"knee_elbow_collapse({ke_dist_norm:.2f})")
                    mark_uncertain(f"{arm_side}_elbow", f"knee_elbow_collapse({ke_dist_norm:.2f})")
                    issues.append(
                        ValidationIssue(
                            code="KNEE_ELBOW_COLLAPSE",
                            severity="HIGH",
                            joints=[f"{leg_side}_knee", f"{arm_side}_elbow"],
                            message=(
                                f"Suspicious Knee/Elbow co-location between {leg_side}_knee and {arm_side}_elbow "
                                f"({ke_dist_norm:.2f}x torso separation)."
                            ),
                            measured_value=round(ke_dist_norm, 3),
                        )
                    )

        # ------------------------------------------------------------------
        # 4. Suspicious Ankle / Wrist Swapping & Collapse Detection
        # ------------------------------------------------------------------
        ankle_wrist_swap_detected = False

        for arm_side in ("left", "right"):
            sh = kps.get(f"{arm_side}_shoulder")
            el = kps.get(f"{arm_side}_elbow")
            wr = kps.get(f"{arm_side}_wrist")
            if not self._is_present(wr):
                continue
            assert wr is not None

            ankle_sides = ("left", "right") if side_view else (arm_side,)
            for leg_side in ankle_sides:
                hp = kps.get(f"{leg_side}_hip")
                kn = kps.get(f"{leg_side}_knee")
                an = kps.get(f"{leg_side}_ankle")
                if not self._is_present(an):
                    continue
                assert an is not None

                aw_dist_norm = _dist(an, wr) / scale_ref

                # (4a) Cross-chain swap check: Ankle predicted at forearm tip & Wrist predicted at shank tip
                if self._is_present(el) and self._is_present(kn):
                    assert el is not None and kn is not None
                    direct_distal = _dist(el, wr) + _dist(kn, an)
                    swapped_distal = _dist(el, an) + _dist(kn, wr)
                    distal_stretched = (_dist(el, wr) > 1.15 * scale_ref) or (_dist(kn, an) > 1.25 * scale_ref)
                    if direct_distal > 1e-3 and swapped_distal < 0.72 * direct_distal and distal_stretched:
                        ankle_wrist_swap_detected = True
                        mark_uncertain(f"{arm_side}_wrist", "ankle_wrist_cross_chain_swap")
                        mark_uncertain(f"{leg_side}_ankle", "ankle_wrist_cross_chain_swap")
                        issues.append(
                            ValidationIssue(
                                code="ANKLE_WRIST_SWAP",
                                severity="HIGH",
                                joints=[f"{leg_side}_ankle", f"{arm_side}_wrist"],
                                message=(
                                    f"Suspected Ankle/Wrist swap between {leg_side}_ankle and {arm_side}_wrist "
                                    f"(swapped distal segments are {(1.0 - swapped_distal / direct_distal) * 100:.0f}% shorter)."
                                ),
                                measured_value=round(swapped_distal / direct_distal, 3),
                            )
                        )
                        continue

                # (4b) Support-point collapse: Ankle and Wrist predicted at nearly identical coordinates
                if aw_dist_norm < 0.12:
                    ankle_wrist_swap_detected = True
                    mark_uncertain(f"{arm_side}_wrist", f"ankle_wrist_collapse({aw_dist_norm:.2f})")
                    mark_uncertain(f"{leg_side}_ankle", f"ankle_wrist_collapse({aw_dist_norm:.2f})")
                    issues.append(
                        ValidationIssue(
                            code="ANKLE_WRIST_COLLAPSE",
                            severity="HIGH",
                            joints=[f"{leg_side}_ankle", f"{arm_side}_wrist"],
                            message=(
                                f"Suspicious Ankle/Wrist co-location between {leg_side}_ankle and {arm_side}_wrist "
                                f"({aw_dist_norm:.2f}x torso separation)."
                            ),
                            measured_value=round(aw_dist_norm, 3),
                        )
                    )
                    continue

                # (4c) Horizontal Planche support-role inversion (even if elbow or knee is missing)
                if self._is_present(sh) and self._is_present(hp):
                    assert sh is not None and hp is not None
                    if (_dist(sh, wr) / scale_ref) > 1.45 and (_dist(sh, an) / scale_ref) < 1.15 and (_dist(hp, wr) < _dist(sh, wr)):
                        ankle_wrist_swap_detected = True
                        mark_uncertain(f"{arm_side}_wrist", "ankle_wrist_support_inversion")
                        mark_uncertain(f"{leg_side}_ankle", "ankle_wrist_support_inversion")
                        issues.append(
                            ValidationIssue(
                                code="ANKLE_WRIST_SWAP",
                                severity="HIGH",
                                joints=[f"{leg_side}_ankle", f"{arm_side}_wrist"],
                                message=(
                                    f"Suspected Ankle/Wrist role inversion: {arm_side}_wrist lies far posterior to shoulder "
                                    f"while {leg_side}_ankle is positioned near shoulder support."
                                ),
                                measured_value=round(_dist(sh, wr) / scale_ref, 3),
                            )
                        )

        # ------------------------------------------------------------------
        # 5. Temporal Consistency & Cross-Frame Swap Detection
        # ------------------------------------------------------------------
        temporal_consistent = True
        if prev_kps:
            prev_torso = self._estimate_torso_scale(prev_kps)
            t_scale = torso_px or prev_torso or 100.0
            gap_scale = max(1.0, math.sqrt(float(max(1, frame_gap))))
            jump_limit = self.max_temporal_jump_torso_ratio * gap_scale

            # (5a) Per-joint displacement velocity check
            for j_name in CORE_LIMB_JOINTS:
                cur_kp = kps.get(j_name)
                prv_kp = prev_kps.get(j_name)
                if self._is_present(cur_kp) and self._is_present(prv_kp):
                    assert cur_kp is not None and prv_kp is not None
                    jump_norm = _dist(cur_kp, prv_kp) / t_scale
                    if jump_norm > jump_limit:
                        temporal_consistent = False
                        mark_uncertain(j_name, f"temporal_jump({jump_norm:.2f})")
                        issues.append(
                            ValidationIssue(
                                code="TEMPORAL_JUMP",
                                severity="MEDIUM",
                                joints=[j_name],
                                message=(
                                    f"Sudden inter-frame jump on {j_name} "
                                    f"({jump_norm:.2f}x torso > {jump_limit:.2f}x limit)."
                                ),
                                measured_value=round(jump_norm, 3),
                            )
                        )

            # (5b) Temporal cross-joint identity swap (Knee <-> Elbow, Ankle <-> Wrist)
            for side in ("left", "right"):
                cur_kn = kps.get(f"{side}_knee")
                cur_el = kps.get(f"{side}_elbow")
                prv_kn = prev_kps.get(f"{side}_knee")
                prv_el = prev_kps.get(f"{side}_elbow")

                if self._is_present(cur_kn) and self._is_present(prv_kn) and self._is_present(prv_el):
                    assert cur_kn is not None and prv_kn is not None and prv_el is not None
                    if (_dist(cur_kn, prv_el) / t_scale) < 0.18 and (_dist(cur_kn, prv_kn) / t_scale) > 0.32:
                        temporal_consistent = False
                        knee_elbow_swap_detected = True
                        mark_uncertain(f"{side}_knee", "temporal_jump_to_previous_elbow")
                        issues.append(
                            ValidationIssue(
                                code="KNEE_ELBOW_TEMPORAL_SWAP",
                                severity="HIGH",
                                joints=[f"{side}_knee", f"{side}_elbow"],
                                message=f"{side}_knee jumped onto previous frame's {side}_elbow position.",
                                measured_value=round(_dist(cur_kn, prv_el) / t_scale, 3),
                            )
                        )

                if self._is_present(cur_el) and self._is_present(prv_el) and self._is_present(prv_kn):
                    assert cur_el is not None and prv_el is not None and prv_kn is not None
                    if (_dist(cur_el, prv_kn) / t_scale) < 0.18 and (_dist(cur_el, prv_el) / t_scale) > 0.32:
                        temporal_consistent = False
                        knee_elbow_swap_detected = True
                        mark_uncertain(f"{side}_elbow", "temporal_jump_to_previous_knee")
                        issues.append(
                            ValidationIssue(
                                code="KNEE_ELBOW_TEMPORAL_SWAP",
                                severity="HIGH",
                                joints=[f"{side}_elbow", f"{side}_knee"],
                                message=f"{side}_elbow jumped onto previous frame's {side}_knee position.",
                                measured_value=round(_dist(cur_el, prv_kn) / t_scale, 3),
                            )
                        )

                cur_an = kps.get(f"{side}_ankle")
                cur_wr = kps.get(f"{side}_wrist")
                prv_an = prev_kps.get(f"{side}_ankle")
                prv_wr = prev_kps.get(f"{side}_wrist")

                if self._is_present(cur_an) and self._is_present(prv_an) and self._is_present(prv_wr):
                    assert cur_an is not None and prv_an is not None and prv_wr is not None
                    if (_dist(cur_an, prv_wr) / t_scale) < 0.18 and (_dist(cur_an, prv_an) / t_scale) > 0.32:
                        temporal_consistent = False
                        ankle_wrist_swap_detected = True
                        mark_uncertain(f"{side}_ankle", "temporal_jump_to_previous_wrist")
                        issues.append(
                            ValidationIssue(
                                code="ANKLE_WRIST_TEMPORAL_SWAP",
                                severity="HIGH",
                                joints=[f"{side}_ankle", f"{side}_wrist"],
                                message=f"{side}_ankle jumped onto previous frame's {side}_wrist position.",
                                measured_value=round(_dist(cur_an, prv_wr) / t_scale, 3),
                            )
                        )

                if self._is_present(cur_wr) and self._is_present(prv_wr) and self._is_present(prv_an):
                    assert cur_wr is not None and prv_wr is not None and prv_an is not None
                    if (_dist(cur_wr, prv_an) / t_scale) < 0.18 and (_dist(cur_wr, prv_wr) / t_scale) > 0.32:
                        temporal_consistent = False
                        ankle_wrist_swap_detected = True
                        mark_uncertain(f"{side}_wrist", "temporal_jump_to_previous_ankle")
                        issues.append(
                            ValidationIssue(
                                code="ANKLE_WRIST_TEMPORAL_SWAP",
                                severity="HIGH",
                                joints=[f"{side}_wrist", f"{side}_ankle"],
                                message=f"{side}_wrist jumped onto previous frame's {side}_ankle position.",
                                measured_value=round(_dist(cur_wr, prv_an) / t_scale, 3),
                            )
                        )

        # ------------------------------------------------------------------
        # 6. Assemble Joint Statuses (preserving exact coordinates/confidence/visibility)
        # ------------------------------------------------------------------
        joint_statuses: Dict[str, JointValidationStatus] = {}
        uncertain_joints: List[str] = []
        missing_keypoints = [j for j in CORE_LIMB_JOINTS if j in missing_set]

        for j_name in COCO_KEYPOINTS:
            kp = kps.get(j_name)
            if kp is None:
                joint_statuses[j_name] = JointValidationStatus(
                    name=j_name,
                    x=0.0,
                    y=0.0,
                    confidence=0.0,
                    visible=False,
                    reliability=JointReliability.MISSING,
                    reasons=["keypoint_not_present"],
                )
                continue

            if not self._is_present(kp):
                joint_statuses[j_name] = JointValidationStatus(
                    name=j_name,
                    x=kp.x,
                    y=kp.y,
                    confidence=kp.confidence,
                    visible=kp.visible,
                    reliability=JointReliability.MISSING,
                    reasons=["below_confidence_or_invisible"],
                )
            elif uncertain_reasons.get(j_name):
                uncertain_joints.append(j_name)
                joint_statuses[j_name] = JointValidationStatus(
                    name=j_name,
                    x=kp.x,
                    y=kp.y,
                    confidence=kp.confidence,
                    visible=kp.visible,
                    reliability=JointReliability.UNCERTAIN,
                    reasons=list(uncertain_reasons[j_name]),
                )
            else:
                joint_statuses[j_name] = JointValidationStatus(
                    name=j_name,
                    x=kp.x,
                    y=kp.y,
                    confidence=kp.confidence,
                    visible=kp.visible,
                    reliability=JointReliability.RELIABLE,
                    reasons=[],
                )

        has_any_arm = arm_chain_valid.get("left", False) or arm_chain_valid.get("right", False)
        has_any_torso = torso_px is not None
        high_severity = any(iss.severity == "HIGH" for iss in issues)

        is_valid = bool(
            has_any_torso
            and has_any_arm
            and not knee_elbow_swap_detected
            and not ankle_wrist_swap_detected
            and not high_severity
        )
        is_uncertain = len(uncertain_joints) > 0 or knee_elbow_swap_detected or ankle_wrist_swap_detected

        # Uncertainty score [0.0, 1.0]
        base_unc = (len(uncertain_joints) * 0.12) + (len(missing_keypoints) * 0.05)
        if knee_elbow_swap_detected:
            base_unc += 0.45
        if ankle_wrist_swap_detected:
            base_unc += 0.45
        if not temporal_consistent:
            base_unc += 0.20
        uncertainty_score = max(0.0, min(1.0, round(base_unc, 4)))

        return AnatomicalValidationResult(
            is_valid=is_valid,
            is_uncertain=is_uncertain,
            uncertainty_score=uncertainty_score,
            torso_scale_px=round(torso_px, 2) if torso_px is not None else None,
            arm_chain_valid=arm_chain_valid,
            leg_chain_valid=leg_chain_valid,
            temporal_consistent=temporal_consistent,
            knee_elbow_swap_detected=knee_elbow_swap_detected,
            ankle_wrist_swap_detected=ankle_wrist_swap_detected,
            missing_wrist_detected=missing_wrist_detected,
            missing_ankle_detected=missing_ankle_detected,
            uncertain_joints=uncertain_joints,
            missing_keypoints=missing_keypoints,
            joint_statuses=joint_statuses,
            issues=issues,
        )


class AnatomicalSequenceValidator:
    """Stateful wrapper around `AnatomicalValidator` for video / live frame streams."""

    def __init__(self, validator: Optional[AnatomicalValidator] = None, side_view: bool = True):
        self.validator = validator or AnatomicalValidator()
        self.side_view = side_view
        self._last_keypoints: Optional[Dict[str, KeypointData]] = None
        self._last_frame_idx: Optional[int] = None
        self.results: List[AnatomicalValidationResult] = []

    def reset(self) -> None:
        self._last_keypoints = None
        self._last_frame_idx = None
        self.results.clear()

    def step(
        self,
        keypoints: Optional[KeypointInput],
        frame_index: Optional[int] = None,
    ) -> AnatomicalValidationResult:
        gap = 1
        if frame_index is not None and self._last_frame_idx is not None:
            gap = max(1, frame_index - self._last_frame_idx)

        res = self.validator.validate_frame(
            keypoints=keypoints,
            previous_keypoints=self._last_keypoints,
            side_view=self.side_view,
            frame_gap=gap,
        )
        self.results.append(res)

        coerced = self.validator._coerce_keypoints(keypoints)
        if coerced:
            self._last_keypoints = coerced
            if frame_index is not None:
                self._last_frame_idx = frame_index
        else:
            self._last_keypoints = None
            self._last_frame_idx = None

        return res

    def summarize(self) -> Dict[str, Any]:
        total = len(self.results)
        if total == 0:
            return {
                "evaluatedFrames": 0,
                "validFrames": 0,
                "uncertainFrames": 0,
                "kneeElbowSwapFrames": 0,
                "ankleWristSwapFrames": 0,
                "missingWristFrames": 0,
                "missingAnkleFrames": 0,
                "temporalInconsistentFrames": 0,
                "meanUncertaintyScore": 0.0,
            }

        return {
            "evaluatedFrames": total,
            "validFrames": sum(1 for r in self.results if r.is_valid),
            "uncertainFrames": sum(1 for r in self.results if r.is_uncertain),
            "kneeElbowSwapFrames": sum(1 for r in self.results if r.knee_elbow_swap_detected),
            "ankleWristSwapFrames": sum(1 for r in self.results if r.ankle_wrist_swap_detected),
            "missingWristFrames": sum(1 for r in self.results if r.missing_wrist_detected),
            "missingAnkleFrames": sum(1 for r in self.results if r.missing_ankle_detected),
            "temporalInconsistentFrames": sum(1 for r in self.results if not r.temporal_consistent),
            "meanUncertaintyScore": round(sum(r.uncertainty_score for r in self.results) / total, 3),
        }
