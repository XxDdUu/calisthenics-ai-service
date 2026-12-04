"""
Comparative Evaluation & Benchmarking Script:
Original General YOLOv8-Pose vs Fine-Tuned Planche YOLOv8-Pose.

Evaluates both independent models on the same held-out Planche side-view test dataset
and computes:
- Keypoint OKS & COCO mAP (`mAP@0.50`, `mAP@0.75`, `mAP@0.50:0.95`)
- PCK (`PCK@0.10`, `PCK@0.20`) normalized by ground-truth torso scale
- Normalized Mean Error (NME) overall, per-keypoint, and across focus joints
- Knee/Elbow confusion rate (against GT + anatomical validator rate)
- Ankle/Wrist confusion rate (against GT + anatomical validator rate)
- Missing keypoint rate (overall, focus joints, wrist, ankle)
- Per-keypoint & 6-joint-group breakdown (shoulder, elbow, wrist, hip, knee, ankle)
- Side-by-side visualized prediction panels (Ground Truth | General | Planche)

Integrity guarantees:
- Never fabricates performance metrics.
- Never pretends the General model is the specialized Planche model when `best.pt` is absent.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.pose.yolo_pose import COCO_KEYPOINTS, SKELETON_CONNECTIONS, YOLOPoseEstimator, _resolve_model_path
from app.schemas.analysis import KeypointData, PoseKeypoints
from app.validation.anatomical_validator import AnatomicalValidator, JointReliability

logger = logging.getLogger(__name__)

# Official COCO-17 keypoint OKS sigmas
COCO_OKS_SIGMAS: np.ndarray = np.array(
    [
        0.026, 0.025, 0.025, 0.035, 0.035,  # nose, left_eye, right_eye, left_ear, right_ear
        0.079, 0.079,                        # left_shoulder, right_shoulder
        0.072, 0.072,                        # left_elbow, right_elbow
        0.062, 0.062,                        # left_wrist, right_wrist
        0.107, 0.107,                        # left_hip, right_hip
        0.087, 0.087,                        # left_knee, right_knee
        0.089, 0.089,                        # left_ankle, right_ankle
    ],
    dtype=np.float64,
)

FOCUS_JOINT_GROUPS: Dict[str, Tuple[int, int]] = {
    "shoulder": (5, 6),
    "elbow": (7, 8),
    "wrist": (9, 10),
    "hip": (11, 12),
    "knee": (13, 14),
    "ankle": (15, 16),
}

FOCUS_KEYPOINT_INDICES: Tuple[int, ...] = (5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
IMAGE_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass
class GroundTruthSample:
    stem: str
    image_path: Path
    label_path: Path
    width: int
    height: int
    bbox_xywh_px: Tuple[float, float, float, float]  # (cx, cy, w, h) in pixels
    keypoints_px: np.ndarray  # shape (17, 3): [x_px, y_px, visibility in {0,1,2}]


def load_yolo_pose_test_samples(
    images_dir: Path,
    labels_dir: Path,
) -> List[GroundTruthSample]:
    """Load matched `(image, YOLO-Pose .txt label)` samples from a held-out split."""
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    if not images_dir.exists() or not labels_dir.exists():
        return []

    samples: List[GroundTruthSample] = []
    for img_path in sorted(images_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            continue

        # Select primary foreground person annotation (largest bbox area if multi-person)
        best_bbox: Optional[Tuple[float, float, float, float]] = None
        best_kpts: Optional[np.ndarray] = None
        best_area = -1.0

        for line in lines:
            parts = line.split()
            if len(parts) < 56:
                continue
            cx = float(parts[1]) * w
            cy = float(parts[2]) * h
            bw = float(parts[3]) * w
            bh = float(parts[4]) * h
            area = bw * bh
            if area > best_area:
                kpts = np.zeros((17, 3), dtype=np.float64)
                for i in range(17):
                    base = 5 + i * 3
                    kpts[i, 0] = float(parts[base]) * w
                    kpts[i, 1] = float(parts[base + 1]) * h
                    kpts[i, 2] = float(parts[base + 2])
                best_area = area
                best_bbox = (cx, cy, bw, bh)
                best_kpts = kpts

        if best_bbox is not None and best_kpts is not None:
            samples.append(
                GroundTruthSample(
                    stem=img_path.stem,
                    image_path=img_path,
                    label_path=lbl_path,
                    width=w,
                    height=h,
                    bbox_xywh_px=best_bbox,
                    keypoints_px=best_kpts,
                )
            )
    return samples


def compute_gt_norm_scale(sample: GroundTruthSample) -> float:
    """
    Compute anatomical normalization scale (pixels) from ground-truth torso length,
    falling back to `0.5 * bbox_diagonal` if shoulders/hips are unlabeled.
    """
    kpts = sample.keypoints_px
    sh_pts = [kpts[i, :2] for i in (5, 6) if kpts[i, 2] > 0]
    hp_pts = [kpts[i, :2] for i in (11, 12) if kpts[i, 2] > 0]
    if sh_pts and hp_pts:
        sh_mid = np.mean(sh_pts, axis=0)
        hp_mid = np.mean(hp_pts, axis=0)
        torso = float(np.linalg.norm(sh_mid - hp_mid))
        if torso >= 10.0:
            return torso

    _, _, bw, bh = sample.bbox_xywh_px
    return max(10.0, 0.5 * math.hypot(bw, bh))


def compute_coco_oks(
    pred_kpts: Optional[np.ndarray],
    gt_kpts: np.ndarray,
    gt_bbox_xywh_px: Tuple[float, float, float, float],
) -> Tuple[float, Dict[int, float]]:
    """
    Compute standard COCO Object Keypoint Similarity (OKS) in [0.0, 1.0] and per-keypoint OKS.
    `pred_kpts`: shape (17, 3) `[x, y, conf]` or None if no person was detected.
    `gt_kpts`: shape (17, 3) `[x, y, v]`.
    """
    labeled_mask = gt_kpts[:, 2] > 0
    if not np.any(labeled_mask):
        return 0.0, {}

    if pred_kpts is None:
        return 0.0, {int(i): 0.0 for i in np.where(labeled_mask)[0]}

    _, _, bw, bh = gt_bbox_xywh_px
    # Standard COCO scale factor (~0.53 of bounding-box area approximates segmentation area)
    area = max(1.0, float(bw * bh) * 0.53)
    vars_k = (COCO_OKS_SIGMAS * 2.0) ** 2

    per_kp_oks: Dict[int, float] = {}
    oks_vals: List[float] = []
    for idx in range(17):
        if not labeled_mask[idx]:
            continue
        dx = float(pred_kpts[idx, 0] - gt_kpts[idx, 0])
        dy = float(pred_kpts[idx, 1] - gt_kpts[idx, 1])
        d_sq = dx * dx + dy * dy
        val = math.exp(-d_sq / (2.0 * area * float(vars_k[idx])))
        per_kp_oks[idx] = val
        oks_vals.append(val)

    return float(np.mean(oks_vals)) if oks_vals else 0.0, per_kp_oks


def compute_oks_map(
    oks_scores: Sequence[float],
    det_confidences: Sequence[float],
    thresholds: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """
    Compute COCO 101-point interpolated AP across OKS thresholds `0.50:0.05:0.95`.
    Each entry corresponds to 1 ground-truth test sample (`oks=0.0, conf=0.0` when missed).
    """
    n_gt = len(oks_scores)
    if n_gt == 0:
        return {"map50": 0.0, "map75": 0.0, "map50_95": 0.0}

    if thresholds is None:
        thresholds = [round(0.50 + 0.05 * i, 2) for i in range(10)]

    order = np.argsort(-np.asarray(det_confidences, dtype=np.float64))
    sorted_oks = np.asarray(oks_scores, dtype=np.float64)[order]
    sorted_confs = np.asarray(det_confidences, dtype=np.float64)[order]
    detected_mask = sorted_confs > 0.0

    ap_by_thresh: Dict[float, float] = {}
    recall_grid = np.linspace(0.0, 1.0, 101)

    for thr in thresholds:
        tps: List[float] = []
        fps: List[float] = []
        for oks_val, det_ok in zip(sorted_oks, detected_mask):
            if not det_ok:
                continue
            if oks_val >= thr:
                tps.append(1.0)
                fps.append(0.0)
            else:
                tps.append(0.0)
                fps.append(1.0)

        if not tps:
            ap_by_thresh[thr] = 0.0
            continue

        tp_cum = np.cumsum(tps)
        fp_cum = np.cumsum(fps)
        recalls = tp_cum / float(n_gt)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)

        # Monotonically non-increasing precision envelope
        for i in range(len(precisions) - 2, -1, -1):
            if precisions[i] < precisions[i + 1]:
                precisions[i] = precisions[i + 1]

        interp_prec = np.zeros_like(recall_grid)
        for r_idx, r_val in enumerate(recall_grid):
            inds = np.where(recalls >= r_val)[0]
            interp_prec[r_idx] = float(np.max(precisions[inds])) if len(inds) > 0 else 0.0

        ap_by_thresh[thr] = float(np.mean(interp_prec))

    return {
        "map50": round(ap_by_thresh.get(0.50, 0.0), 4),
        "map75": round(ap_by_thresh.get(0.75, 0.0), 4),
        "map50_95": round(float(np.mean(list(ap_by_thresh.values()))), 4),
    }


def pose_keypoints_to_array(pose_kp: Optional[PoseKeypoints]) -> Optional[np.ndarray]:
    """Convert `PoseKeypoints` to a `(17, 3)` `[x, y, confidence]` array."""
    if pose_kp is None or not pose_kp.keypoints:
        return None
    arr = np.zeros((17, 3), dtype=np.float64)
    for idx, name in enumerate(COCO_KEYPOINTS):
        kp = pose_kp.keypoints.get(name)
        if kp is not None:
            arr[idx, 0] = float(kp.x)
            arr[idx, 1] = float(kp.y)
            arr[idx, 2] = float(kp.confidence) if kp.visible else 0.0
    return arr


def _check_pair_confusion(
    pred_kpts: Optional[np.ndarray],
    gt_kpts: np.ndarray,
    group_a_indices: Tuple[int, int],
    group_b_indices: Tuple[int, int],
    norm_scale: float,
    conf_threshold: float,
    proximity_ratio: float = 0.25,
) -> Tuple[int, int, int, int]:
    """
    Evaluate confusion between two anatomical joint pairs (e.g. Knees `(13, 14)` vs Elbows `(7, 8)`).

    Returns:
        `(total_evaluated, total_confused, a_at_gt_b_count, b_at_gt_a_count)`
    """
    gt_a_pts = [gt_kpts[idx, :2] for idx in group_a_indices if gt_kpts[idx, 2] > 0]
    gt_b_pts = [gt_kpts[idx, :2] for idx in group_b_indices if gt_kpts[idx, 2] > 0]
    if not gt_a_pts or not gt_b_pts or pred_kpts is None:
        return 0, 0, 0, 0

    total_eval = 0
    total_conf = 0
    a_at_b = 0
    b_at_a = 0

    # Check A predictions landing closer to GT B than GT A
    for idx_a in group_a_indices:
        if gt_kpts[idx_a, 2] <= 0 or pred_kpts[idx_a, 2] < conf_threshold:
            continue
        total_eval += 1
        pred_pt = pred_kpts[idx_a, :2]
        dist_own = float(np.linalg.norm(pred_pt - gt_kpts[idx_a, :2]))
        dist_other = min(float(np.linalg.norm(pred_pt - gb)) for gb in gt_b_pts)
        # Disambiguate only when GT A and GT B themselves are separated (> 0.12 * norm_scale)
        gt_sep = min(float(np.linalg.norm(gt_kpts[idx_a, :2] - gb)) for gb in gt_b_pts)
        if gt_sep > 0.12 * norm_scale and dist_other < dist_own and dist_other <= proximity_ratio * norm_scale:
            total_conf += 1
            a_at_b += 1

    # Check B predictions landing closer to GT A than GT B
    for idx_b in group_b_indices:
        if gt_kpts[idx_b, 2] <= 0 or pred_kpts[idx_b, 2] < conf_threshold:
            continue
        total_eval += 1
        pred_pt = pred_kpts[idx_b, :2]
        dist_own = float(np.linalg.norm(pred_pt - gt_kpts[idx_b, :2]))
        dist_other = min(float(np.linalg.norm(pred_pt - ga)) for ga in gt_a_pts)
        gt_sep = min(float(np.linalg.norm(gt_kpts[idx_b, :2] - ga)) for ga in gt_a_pts)
        if gt_sep > 0.12 * norm_scale and dist_other < dist_own and dist_other <= proximity_ratio * norm_scale:
            total_conf += 1
            b_at_a += 1

    return total_eval, total_conf, a_at_b, b_at_a


def evaluate_predictions_against_gt(
    samples: Sequence[GroundTruthSample],
    predict_fn: Callable[[np.ndarray], Tuple[bool, Optional[PoseKeypoints]]],
    model_label: str,
    conf_threshold: float = 0.25,
) -> Tuple[Dict[str, Any], Dict[str, Optional[PoseKeypoints]]]:
    """
    Evaluate a pose model predictor function across held-out `GroundTruthSample` items.
    Returns `(metrics_dict, predictions_by_stem)`.
    """
    validator = AnatomicalValidator(conf_threshold=conf_threshold)
    predictions_by_stem: Dict[str, Optional[PoseKeypoints]] = {}

    oks_list: List[float] = []
    det_conf_list: List[float] = []

    kp_labeled_counts = np.zeros(17, dtype=np.int64)
    kp_missing_counts = np.zeros(17, dtype=np.int64)
    kp_pck_01_hits = np.zeros(17, dtype=np.int64)
    kp_pck_02_hits = np.zeros(17, dtype=np.int64)
    kp_oks_sums = np.zeros(17, dtype=np.float64)
    kp_nme_lists: List[List[float]] = [[] for _ in range(17)]
    kp_conf_lists: List[List[float]] = [[] for _ in range(17)]

    ke_eval_total = 0
    ke_conf_total = 0
    knee_at_gt_elbow_total = 0
    elbow_at_gt_knee_total = 0

    aw_eval_total = 0
    aw_conf_total = 0
    ankle_at_gt_wrist_total = 0
    wrist_at_gt_ankle_total = 0

    anat_ke_swap_frames = 0
    anat_aw_swap_frames = 0
    anat_uncertain_frames = 0
    person_detected_frames = 0

    for sample in samples:
        image_np = cv2.imread(str(sample.image_path))
        if image_np is None:
            continue

        ok, pose_kp = predict_fn(image_np)
        pred_pose = pose_kp if (ok and pose_kp is not None) else None
        predictions_by_stem[sample.stem] = pred_pose

        pred_arr = pose_keypoints_to_array(pred_pose)
        det_conf = float(pred_pose.detection_confidence) if pred_pose is not None else 0.0
        if pred_pose is not None:
            person_detected_frames += 1
            anat_res = validator.validate_frame(pred_pose, side_view=True)
            if anat_res.knee_elbow_swap_detected:
                anat_ke_swap_frames += 1
            if anat_res.ankle_wrist_swap_detected:
                anat_aw_swap_frames += 1
            if anat_res.is_uncertain:
                anat_uncertain_frames += 1

        norm_scale = compute_gt_norm_scale(sample)
        sample_oks, per_kp_oks = compute_coco_oks(pred_arr, sample.keypoints_px, sample.bbox_xywh_px)
        oks_list.append(sample_oks)
        det_conf_list.append(det_conf)

        for idx in range(17):
            if sample.keypoints_px[idx, 2] <= 0:
                continue
            kp_labeled_counts[idx] += 1
            kp_oks_sums[idx] += per_kp_oks.get(idx, 0.0)

            if pred_arr is None or pred_arr[idx, 2] < conf_threshold:
                kp_missing_counts[idx] += 1
                continue

            kp_conf_lists[idx].append(float(pred_arr[idx, 2]))
            err_norm = float(np.linalg.norm(pred_arr[idx, :2] - sample.keypoints_px[idx, :2])) / norm_scale
            kp_nme_lists[idx].append(err_norm)
            if err_norm <= 0.10:
                kp_pck_01_hits[idx] += 1
            if err_norm <= 0.20:
                kp_pck_02_hits[idx] += 1

        # Knee (13, 14) <-> Elbow (7, 8) confusion
        ke_e, ke_c, k_at_e, e_at_k = _check_pair_confusion(
            pred_arr, sample.keypoints_px, (13, 14), (7, 8), norm_scale, conf_threshold
        )
        ke_eval_total += ke_e
        ke_conf_total += ke_c
        knee_at_gt_elbow_total += k_at_e
        elbow_at_gt_knee_total += e_at_k

        # Ankle (15, 16) <-> Wrist (9, 10) confusion
        aw_e, aw_c, a_at_w, w_at_a = _check_pair_confusion(
            pred_arr, sample.keypoints_px, (15, 16), (9, 10), norm_scale, conf_threshold
        )
        aw_eval_total += aw_e
        aw_conf_total += aw_c
        ankle_at_gt_wrist_total += a_at_w
        wrist_at_gt_ankle_total += w_at_a

    map_metrics = compute_oks_map(oks_list, det_conf_list)
    total_labeled = int(np.sum(kp_labeled_counts))
    total_missing = int(np.sum(kp_missing_counts))
    all_nmes = [v for sub in kp_nme_lists for v in sub]

    focus_labeled = int(sum(kp_labeled_counts[i] for i in FOCUS_KEYPOINT_INDICES))
    focus_missing = int(sum(kp_missing_counts[i] for i in FOCUS_KEYPOINT_INDICES))
    focus_pck02_hits = int(sum(kp_pck_02_hits[i] for i in FOCUS_KEYPOINT_INDICES))
    focus_nmes = [v for i in FOCUS_KEYPOINT_INDICES for v in kp_nme_lists[i]]

    per_keypoint_metrics: Dict[str, Dict[str, Any]] = {}
    for idx, name in enumerate(COCO_KEYPOINTS):
        lbl_n = int(kp_labeled_counts[idx])
        miss_n = int(kp_missing_counts[idx])
        per_keypoint_metrics[name] = {
            "labeled_count": lbl_n,
            "missing_rate": round(miss_n / lbl_n, 4) if lbl_n > 0 else None,
            "mean_oks": round(float(kp_oks_sums[idx]) / lbl_n, 4) if lbl_n > 0 else None,
            "pck_at_0_1": round(int(kp_pck_01_hits[idx]) / lbl_n, 4) if lbl_n > 0 else None,
            "pck_at_0_2": round(int(kp_pck_02_hits[idx]) / lbl_n, 4) if lbl_n > 0 else None,
            "normalized_mean_error": round(float(np.mean(kp_nme_lists[idx])), 4) if kp_nme_lists[idx] else None,
            "mean_confidence": round(float(np.mean(kp_conf_lists[idx])), 4) if kp_conf_lists[idx] else 0.0,
        }

    focus_group_metrics: Dict[str, Dict[str, Any]] = {}
    for group_name, (i_left, i_right) in FOCUS_JOINT_GROUPS.items():
        grp_lbl = int(kp_labeled_counts[i_left] + kp_labeled_counts[i_right])
        grp_miss = int(kp_missing_counts[i_left] + kp_missing_counts[i_right])
        grp_pck01 = int(kp_pck_01_hits[i_left] + kp_pck_01_hits[i_right])
        grp_pck02 = int(kp_pck_02_hits[i_left] + kp_pck_02_hits[i_right])
        grp_oks = float(kp_oks_sums[i_left] + kp_oks_sums[i_right])
        grp_nmes = kp_nme_lists[i_left] + kp_nme_lists[i_right]
        grp_confs = kp_conf_lists[i_left] + kp_conf_lists[i_right]

        focus_group_metrics[group_name] = {
            "labeled_count": grp_lbl,
            "missing_rate": round(grp_miss / grp_lbl, 4) if grp_lbl > 0 else None,
            "mean_oks": round(grp_oks / grp_lbl, 4) if grp_lbl > 0 else None,
            "pck_at_0_1": round(grp_pck01 / grp_lbl, 4) if grp_lbl > 0 else None,
            "pck_at_0_2": round(grp_pck02 / grp_lbl, 4) if grp_lbl > 0 else None,
            "normalized_mean_error": round(float(np.mean(grp_nmes)), 4) if grp_nmes else None,
            "mean_confidence": round(float(np.mean(grp_confs)), 4) if grp_confs else 0.0,
        }

    n_samples = len(samples)
    metrics_summary: Dict[str, Any] = {
        "model": model_label,
        "status": "EVALUATED",
        "num_test_samples": n_samples,
        "person_detection_rate": round(person_detected_frames / n_samples, 4) if n_samples > 0 else 0.0,
        "mean_oks": round(float(np.mean(oks_list)), 4) if oks_list else 0.0,
        "map50": map_metrics["map50"],
        "map75": map_metrics["map75"],
        "map50_95": map_metrics["map50_95"],
        "pck_at_0_1": round(int(np.sum(kp_pck_01_hits)) / total_labeled, 4) if total_labeled > 0 else 0.0,
        "pck_at_0_2": round(int(np.sum(kp_pck_02_hits)) / total_labeled, 4) if total_labeled > 0 else 0.0,
        "focus_joints_pck_at_0_2": round(focus_pck02_hits / focus_labeled, 4) if focus_labeled > 0 else 0.0,
        "normalized_mean_error": round(float(np.mean(all_nmes)), 4) if all_nmes else None,
        "focus_joints_normalized_mean_error": round(float(np.mean(focus_nmes)), 4) if focus_nmes else None,
        "missing_keypoint_rate": round(total_missing / total_labeled, 4) if total_labeled > 0 else 1.0,
        "focus_joints_missing_rate": round(focus_missing / focus_labeled, 4) if focus_labeled > 0 else 1.0,
        "missing_wrist_rate": focus_group_metrics["wrist"]["missing_rate"],
        "missing_ankle_rate": focus_group_metrics["ankle"]["missing_rate"],
        "knee_elbow_confusion": {
            "evaluated_instances": ke_eval_total,
            "confused_instances": ke_conf_total,
            "confusion_rate": round(ke_conf_total / ke_eval_total, 4) if ke_eval_total > 0 else 0.0,
            "knee_predicted_at_gt_elbow": knee_at_gt_elbow_total,
            "elbow_predicted_at_gt_knee": elbow_at_gt_knee_total,
            "anatomical_validator_swap_frame_rate": round(anat_ke_swap_frames / n_samples, 4) if n_samples > 0 else 0.0,
        },
        "ankle_wrist_confusion": {
            "evaluated_instances": aw_eval_total,
            "confused_instances": aw_conf_total,
            "confusion_rate": round(aw_conf_total / aw_eval_total, 4) if aw_eval_total > 0 else 0.0,
            "ankle_predicted_at_gt_wrist": ankle_at_gt_wrist_total,
            "wrist_predicted_at_gt_ankle": wrist_at_gt_ankle_total,
            "anatomical_validator_swap_frame_rate": round(anat_aw_swap_frames / n_samples, 4) if n_samples > 0 else 0.0,
        },
        "anatomical_uncertain_frame_rate": round(anat_uncertain_frames / n_samples, 4) if n_samples > 0 else 0.0,
        "focus_joint_groups": focus_group_metrics,
        "per_keypoint": per_keypoint_metrics,
    }
    return metrics_summary, predictions_by_stem


def render_comparison_panel(
    image_np: np.ndarray,
    gt_kpts: np.ndarray,
    general_pose: Optional[PoseKeypoints],
    planche_pose: Optional[PoseKeypoints],
    validator: AnatomicalValidator,
) -> np.ndarray:
    """
    Render a 3-panel visual comparison (`Ground Truth | General YOLOv8-Pose | Planche YOLOv8-Pose`),
    highlighting reliable keypoints in green/gold and uncertain/swapped keypoints in red.
    """
    h, w = image_np.shape[:2]

    def _draw_gt(canvas: np.ndarray) -> np.ndarray:
        out = canvas.copy()
        name_to_idx = {name: i for i, name in enumerate(COCO_KEYPOINTS)}
        for a_name, b_name in SKELETON_CONNECTIONS:
            ia, ib = name_to_idx[a_name], name_to_idx[b_name]
            if gt_kpts[ia, 2] > 0 and gt_kpts[ib, 2] > 0:
                cv2.line(
                    out,
                    (int(gt_kpts[ia, 0]), int(gt_kpts[ia, 1])),
                    (int(gt_kpts[ib, 0]), int(gt_kpts[ib, 1])),
                    (255, 200, 0),
                    2,
                    cv2.LINE_AA,
                )
        for idx in FOCUS_KEYPOINT_INDICES:
            if gt_kpts[idx, 2] > 0:
                cv2.circle(out, (int(gt_kpts[idx, 0]), int(gt_kpts[idx, 1])), 5, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.putText(out, "Ground Truth", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        return out

    def _draw_pred(canvas: np.ndarray, pose: Optional[PoseKeypoints], title: str) -> np.ndarray:
        out = canvas.copy()
        if pose is None or not pose.keypoints:
            cv2.putText(out, f"{title} (NO POSE / UNAVAILABLE)", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 80, 255), 2, cv2.LINE_AA)
            return out

        anat = validator.validate_frame(pose, side_view=True)
        kps = pose.keypoints
        for a_name, b_name in SKELETON_CONNECTIONS:
            ka, kb = kps.get(a_name), kps.get(b_name)
            if ka and kb and ka.visible and kb.visible:
                cv2.line(out, (int(ka.x), int(ka.y)), (int(kb.x), int(kb.y)), (0, 255, 128), 2, cv2.LINE_AA)

        for idx in FOCUS_KEYPOINT_INDICES:
            j_name = COCO_KEYPOINTS[idx]
            kp = kps.get(j_name)
            if kp and kp.visible:
                st = anat.joint_statuses.get(j_name)
                is_unc = st is not None and st.reliability == JointReliability.UNCERTAIN
                color = (0, 0, 255) if is_unc else (0, 215, 255)
                cv2.circle(out, (int(kp.x), int(kp.y)), 6 if is_unc else 5, color, -1, cv2.LINE_AA)

        cv2.putText(out, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        if anat.knee_elbow_swap_detected or anat.ankle_wrist_swap_detected:
            warn_txt = "SWAP SUSPECTED"
            cv2.putText(out, warn_txt, (12, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)
        return out

    p_gt = _draw_gt(image_np)
    p_gen = _draw_pred(image_np, general_pose, "General YOLOv8-Pose")
    p_pl = _draw_pred(image_np, planche_pose, "Planche YOLOv8-Pose")
    return np.hstack([p_gt, p_gen, p_pl])


def format_markdown_summary(report: Dict[str, Any]) -> str:
    """Build a concise, readable Markdown benchmark report."""
    lines = [
        "# Planche YOLOv8-Pose Evaluation Report",
        "",
        f"- **Generated (UTC)**: `{report.get('timestamp_utc')}`",
        f"- **Dataset YAML**: `{report.get('data_yaml')}`",
        f"- **Held-Out Test Samples**: `{report.get('num_test_samples', 0)}`",
        f"- **Status**: `{report.get('status')}`",
        "",
    ]

    gen = report.get("general_model", {})
    plc = report.get("planche_model", {})

    if report.get("num_test_samples", 0) == 0:
        lines.append("> Held-out test dataset is currently empty (`0` annotated image/label pairs). No metrics were fabricated.")
        return "\n".join(lines) + "\n"

    def _fmt(val: Any) -> str:
        if val is None:
            return "N/A"
        if isinstance(val, float):
            return f"{val:.4f}"
        return str(val)

    lines.extend(
        [
            "## Overall Comparison",
            "",
            "| Metric | General YOLOv8-Pose | Planche YOLOv8-Pose |",
            "| --- | --- | --- |",
            f"| Model Status | `{gen.get('status')}` | `{plc.get('status')}` |",
            f"| Mean OKS | {_fmt(gen.get('mean_oks'))} | {_fmt(plc.get('mean_oks'))} |",
            f"| Keypoint mAP@0.50 | {_fmt(gen.get('map50'))} | {_fmt(plc.get('map50'))} |",
            f"| Keypoint mAP@0.50:0.95 | {_fmt(gen.get('map50_95'))} | {_fmt(plc.get('map50_95'))} |",
            f"| PCK@0.20 (All 17) | {_fmt(gen.get('pck_at_0_2'))} | {_fmt(plc.get('pck_at_0_2'))} |",
            f"| PCK@0.20 (Focus 6 Groups) | {_fmt(gen.get('focus_joints_pck_at_0_2'))} | {_fmt(plc.get('focus_joints_pck_at_0_2'))} |",
            f"| Normalized Mean Error (NME) | {_fmt(gen.get('normalized_mean_error'))} | {_fmt(plc.get('normalized_mean_error'))} |",
            f"| Missing Keypoint Rate | {_fmt(gen.get('missing_keypoint_rate'))} | {_fmt(plc.get('missing_keypoint_rate'))} |",
            f"| Missing Wrist Rate | {_fmt(gen.get('missing_wrist_rate'))} | {_fmt(plc.get('missing_wrist_rate'))} |",
            f"| Missing Ankle Rate | {_fmt(gen.get('missing_ankle_rate'))} | {_fmt(plc.get('missing_ankle_rate'))} |",
            f"| Knee/Elbow Confusion Rate | {_fmt((gen.get('knee_elbow_confusion') or {}).get('confusion_rate'))} | {_fmt((plc.get('knee_elbow_confusion') or {}).get('confusion_rate'))} |",
            f"| Ankle/Wrist Confusion Rate | {_fmt((gen.get('ankle_wrist_confusion') or {}).get('confusion_rate'))} | {_fmt((plc.get('ankle_wrist_confusion') or {}).get('confusion_rate'))} |",
            "",
            "## Focus Joint Groups (`shoulder, elbow, wrist, hip, knee, ankle`)",
            "",
            "| Joint Group | General PCK@0.2 | Planche PCK@0.2 | General NME | Planche NME | General Missing | Planche Missing |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    gen_fg = gen.get("focus_joint_groups") or {}
    plc_fg = plc.get("focus_joint_groups") or {}
    for j_grp in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"):
        g_row = gen_fg.get(j_grp, {})
        p_row = plc_fg.get(j_grp, {})
        lines.append(
            f"| `{j_grp}` | {_fmt(g_row.get('pck_at_0_2'))} | {_fmt(p_row.get('pck_at_0_2'))} "
            f"| {_fmt(g_row.get('normalized_mean_error'))} | {_fmt(p_row.get('normalized_mean_error'))} "
            f"| {_fmt(g_row.get('missing_rate'))} | {_fmt(p_row.get('missing_rate'))} |"
        )

    return "\n".join(lines) + "\n"


def run_comparative_evaluation(
    data_yaml: Path,
    general_weights: str = "models/yolov8n-pose.pt",
    planche_weights: str = "models/specialized/planche/best.pt",
    output_dir: Path = PROJECT_ROOT / "evaluation" / "results",
    device: str = "cpu",
    planche_imgsz: int = 960,
    conf_threshold: float = 0.25,
    max_visualizations: int = 20,
) -> Dict[str, Any]:
    """
    Run comparative evaluation of General vs Planche YOLOv8-Pose on the held-out test split.
    """
    data_yaml = Path(data_yaml).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found at '{data_yaml}'.")

    with open(data_yaml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    raw_root = Path(cfg.get("path", "."))
    if not raw_root.is_absolute():
        repo_rel = (PROJECT_ROOT / raw_root).resolve()
        yaml_rel = (data_yaml.parent / raw_root).resolve()
        dataset_root = repo_rel if repo_rel.exists() else yaml_rel
    else:
        dataset_root = raw_root

    rel_test_imgs = cfg.get("test", "images/test")
    test_images_dir = (dataset_root / rel_test_imgs).resolve()
    rel_parts = list(Path(rel_test_imgs).parts)
    if "images" in rel_parts:
        rel_parts[rel_parts.index("images")] = "labels"
        test_labels_dir = (dataset_root / Path(*rel_parts)).resolve()
    else:
        test_labels_dir = (dataset_root / "labels" / "test").resolve()

    samples = load_yolo_pose_test_samples(test_images_dir, test_labels_dir)

    resolved_general = _resolve_model_path(general_weights)
    planche_candidate = Path(planche_weights)
    if not planche_candidate.is_absolute():
        planche_candidate = (PROJECT_ROOT / planche_candidate).resolve()

    planche_exists = planche_candidate.is_file() and (
        not os.path.isfile(resolved_general) or not os.path.samefile(str(planche_candidate), resolved_general)
    )

    report: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "data_yaml": str(data_yaml),
        "test_images_dir": str(test_images_dir),
        "test_labels_dir": str(test_labels_dir),
        "num_test_samples": len(samples),
        "general_weights_path": resolved_general,
        "planche_weights_path": str(planche_candidate),
        "planche_weights_available": planche_exists,
    }

    if not samples:
        report["status"] = "TEST_DATASET_EMPTY"
        report["message"] = (
            f"Held-out Planche test set at '{test_images_dir}' has 0 annotated image/label pairs. "
            "Populate datasets/planche/images/test and datasets/planche/labels/test before benchmarking."
        )
        report["general_model"] = {"status": "SKIPPED_EMPTY_TEST_SET"}
        report["planche_model"] = {
            "status": "SKIPPED_EMPTY_TEST_SET" if planche_exists else "MODEL_UNAVAILABLE"
        }
    else:
        gen_estimator = YOLOPoseEstimator(model_path=resolved_general, device=device, imgsz=None)
        gen_metrics, gen_preds = evaluate_predictions_against_gt(
            samples=samples,
            predict_fn=gen_estimator.estimate_pose,
            model_label="general_yolov8n_pose",
            conf_threshold=conf_threshold,
        )
        report["general_model"] = gen_metrics

        plc_preds: Dict[str, Optional[PoseKeypoints]] = {}
        if planche_exists:
            plc_estimator = YOLOPoseEstimator(
                model_path=str(planche_candidate),
                device=device,
                imgsz=planche_imgsz,
            )
            plc_metrics, plc_preds = evaluate_predictions_against_gt(
                samples=samples,
                predict_fn=plc_estimator.estimate_pose,
                model_label="specialized_planche_yolov8n_pose",
                conf_threshold=conf_threshold,
            )
            report["planche_model"] = plc_metrics
            report["status"] = "COMPARISON_COMPLETED"
            report["deltas_planche_minus_general"] = {
                "mean_oks": round(plc_metrics["mean_oks"] - gen_metrics["mean_oks"], 4),
                "map50": round(plc_metrics["map50"] - gen_metrics["map50"], 4),
                "map50_95": round(plc_metrics["map50_95"] - gen_metrics["map50_95"], 4),
                "pck_at_0_2": round(plc_metrics["pck_at_0_2"] - gen_metrics["pck_at_0_2"], 4),
                "missing_keypoint_rate": round(
                    plc_metrics["missing_keypoint_rate"] - gen_metrics["missing_keypoint_rate"], 4
                ),
                "knee_elbow_confusion_rate": round(
                    plc_metrics["knee_elbow_confusion"]["confusion_rate"]
                    - gen_metrics["knee_elbow_confusion"]["confusion_rate"],
                    4,
                ),
                "ankle_wrist_confusion_rate": round(
                    plc_metrics["ankle_wrist_confusion"]["confusion_rate"]
                    - gen_metrics["ankle_wrist_confusion"]["confusion_rate"],
                    4,
                ),
            }
        else:
            report["planche_model"] = {
                "model": "specialized_planche_yolov8n_pose",
                "status": "MODEL_UNAVAILABLE",
                "message": (
                    f"Fine-tuned Planche weights not found at '{planche_candidate}'. "
                    "General model was NOT substituted."
                ),
            }
            report["status"] = "PARTIAL_GENERAL_ONLY"

        # Save side-by-side visualization panels
        vis_dir = output_dir / "visualizations"
        vis_dir.mkdir(parents=True, exist_ok=True)
        validator = AnatomicalValidator(conf_threshold=conf_threshold)
        saved_vis: List[str] = []
        for sample in samples[: max(0, max_visualizations)]:
            img = cv2.imread(str(sample.image_path))
            if img is None:
                continue
            panel = render_comparison_panel(
                image_np=img,
                gt_kpts=sample.keypoints_px,
                general_pose=gen_preds.get(sample.stem),
                planche_pose=plc_preds.get(sample.stem),
                validator=validator,
            )
            out_vis_path = vis_dir / f"{sample.stem}_comparison.jpg"
            if cv2.imwrite(str(out_vis_path), panel, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
                saved_vis.append(str(out_vis_path))
        report["saved_visualizations"] = saved_vis

    json_path = output_dir / "evaluation_report.json"
    md_path = output_dir / "evaluation_summary.md"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(format_markdown_summary(report))

    report["report_json_path"] = str(json_path)
    report["report_markdown_path"] = str(md_path)
    return report


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate Original General YOLOv8-Pose vs Fine-Tuned Planche YOLOv8-Pose"
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "planche" / "planche.yaml",
        help="Path to planche.yaml",
    )
    parser.add_argument(
        "--general-weights",
        type=str,
        default="models/yolov8n-pose.pt",
        help="Path to General YOLOv8n-Pose weights",
    )
    parser.add_argument(
        "--planche-weights",
        type=str,
        default="models/specialized/planche/best.pt",
        help="Path to fine-tuned Planche YOLOv8n-Pose weights",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "results",
        help="Directory for JSON/Markdown reports and visualization panels",
    )
    parser.add_argument("--device", type=str, default="cpu", help="Inference device (cpu, cuda, mps, auto)")
    parser.add_argument("--planche-imgsz", type=int, default=960, help="Inference imgsz for Planche model")
    parser.add_argument("--conf-threshold", type=float, default=0.25, help="Keypoint confidence threshold")
    parser.add_argument("--max-visualizations", type=int, default=20, help="Max comparison panels to save")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    parser = _build_cli()
    args = parser.parse_args(argv)

    report = run_comparative_evaluation(
        data_yaml=args.data,
        general_weights=args.general_weights,
        planche_weights=args.planche_weights,
        output_dir=args.output_dir,
        device=args.device,
        planche_imgsz=args.planche_imgsz,
        conf_threshold=args.conf_threshold,
        max_visualizations=args.max_visualizations,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
