"""Unit tests for the independent Anatomical Keypoint Validator."""

from __future__ import annotations

import copy
from typing import Dict, Tuple

import numpy as np
import pytest

from app.pose.yolo_pose import COCO_KEYPOINTS
from app.schemas.analysis import KeypointData, PoseKeypoints
from app.validation.anatomical_validator import (
    AnatomicalSequenceValidator,
    AnatomicalValidator,
    JointReliability,
)


def _make_planche_keypoints(
    progression: str = "full",
    conf: float = 0.92,
) -> Dict[str, KeypointData]:
    """Build anatomically realistic horizontal side-view Planche COCO-17 keypoints."""
    # Torso length ~ 120 px: shoulder at (250, 250), hip at (370, 255)
    base: Dict[str, Tuple[float, float]] = {
        "nose": (210.0, 240.0),
        "left_eye": (216.0, 234.0),
        "right_eye": (218.0, 235.0),
        "left_ear": (228.0, 236.0),
        "right_ear": (230.0, 237.0),
        "left_shoulder": (250.0, 250.0),
        "right_shoulder": (253.0, 252.0),
        "left_elbow": (268.0, 312.0),     # upper arm ~ 64.5 px (~0.54x torso)
        "right_elbow": (271.0, 314.0),
        "left_wrist": (282.0, 372.0),     # forearm ~ 61.6 px (~0.51x torso)
        "right_wrist": (285.0, 374.0),
        "left_hip": (370.0, 255.0),
        "right_hip": (373.0, 257.0),
    }

    if progression == "tuck":
        # Tight tuck: knees pulled under torso forward toward chest, ankles tucked back under hips
        # Thigh ~ 78 px (0.65x torso), shank ~ 74 px (0.62x torso)
        base.update(
            {
                "left_knee": (306.0, 300.0),
                "right_knee": (309.0, 302.0),
                "left_ankle": (376.0, 324.0),
                "right_ankle": (379.0, 326.0),
            }
        )
    else:
        # Extended Full Planche: thigh ~ 105 px (0.87x torso), shank ~ 100 px (0.83x torso)
        base.update(
            {
                "left_knee": (475.0, 256.0),
                "right_knee": (478.0, 258.0),
                "left_ankle": (575.0, 255.0),
                "right_ankle": (578.0, 257.0),
            }
        )

    return {
        name: KeypointData(
            x=coords[0],
            y=coords[1],
            confidence=conf,
            name=name,
            visible=conf >= 0.25,
        )
        for name, coords in base.items()
    }


def test_valid_full_and_tuck_planche_pass_validation():
    validator = AnatomicalValidator()

    full_kps = _make_planche_keypoints("full")
    res_full = validator.validate_frame(full_kps, side_view=True)
    assert res_full.is_valid is True
    assert res_full.is_uncertain is False
    assert res_full.knee_elbow_swap_detected is False
    assert res_full.ankle_wrist_swap_detected is False
    assert res_full.arm_chain_valid == {"left": True, "right": True}
    assert res_full.leg_chain_valid == {"left": True, "right": True}
    assert res_full.uncertain_joints == []

    # Legitimate Tuck Planche (knees near chest/elbows with valid thigh & shank lengths) must NOT false-trigger swap
    tuck_kps = _make_planche_keypoints("tuck")
    res_tuck = validator.validate_frame(tuck_kps, side_view=True)
    assert res_tuck.is_valid is True
    assert res_tuck.knee_elbow_swap_detected is False
    assert res_tuck.ankle_wrist_swap_detected is False


def test_knee_elbow_swap_detected_without_mutating_coordinates():
    validator = AnatomicalValidator()
    kps = _make_planche_keypoints("full")

    # Swap left_knee and left_elbow coordinates
    orig_elbow_xy = (kps["left_elbow"].x, kps["left_elbow"].y)
    orig_knee_xy = (kps["left_knee"].x, kps["left_knee"].y)
    kps["left_elbow"] = KeypointData(
        x=orig_knee_xy[0], y=orig_knee_xy[1], confidence=0.78, name="left_elbow", visible=True
    )
    kps["left_knee"] = KeypointData(
        x=orig_elbow_xy[0], y=orig_elbow_xy[1], confidence=0.81, name="left_knee", visible=True
    )
    snapshot = copy.deepcopy(kps)

    res = validator.validate_frame(kps, side_view=True)

    assert res.knee_elbow_swap_detected is True
    assert res.is_valid is False
    assert res.is_uncertain is True
    assert "left_knee" in res.uncertain_joints
    assert "left_elbow" in res.uncertain_joints

    # Strict non-mutation & non-swapping check
    for j_name in COCO_KEYPOINTS:
        assert kps[j_name].x == snapshot[j_name].x
        assert kps[j_name].y == snapshot[j_name].y
        assert kps[j_name].confidence == snapshot[j_name].confidence
        assert kps[j_name].visible == snapshot[j_name].visible
        assert res.joint_statuses[j_name].x == snapshot[j_name].x
        assert res.joint_statuses[j_name].y == snapshot[j_name].y
        assert res.joint_statuses[j_name].confidence == snapshot[j_name].confidence


def test_ankle_wrist_swap_and_collapse_detected():
    validator = AnatomicalValidator()

    # Case 1: Cross-chain Ankle <-> Wrist swap
    kps_swap = _make_planche_keypoints("full")
    orig_wr = (kps_swap["left_wrist"].x, kps_swap["left_wrist"].y)
    orig_an = (kps_swap["left_ankle"].x, kps_swap["left_ankle"].y)
    kps_swap["left_wrist"] = KeypointData(x=orig_an[0], y=orig_an[1], confidence=0.80, name="left_wrist", visible=True)
    kps_swap["left_ankle"] = KeypointData(x=orig_wr[0], y=orig_wr[1], confidence=0.77, name="left_ankle", visible=True)

    res_swap = validator.validate_frame(kps_swap, side_view=True)
    assert res_swap.ankle_wrist_swap_detected is True
    assert res_swap.is_valid is False
    assert "left_wrist" in res_swap.uncertain_joints
    assert "left_ankle" in res_swap.uncertain_joints

    # Case 2: Ankle collapsed directly onto Wrist support point
    kps_col = _make_planche_keypoints("tuck")
    kps_col["left_ankle"] = KeypointData(
        x=kps_col["left_wrist"].x + 2.0,
        y=kps_col["left_wrist"].y - 1.0,
        confidence=0.65,
        name="left_ankle",
        visible=True,
    )
    res_col = validator.validate_frame(kps_col, side_view=True)
    assert res_col.ankle_wrist_swap_detected is True
    assert "left_ankle" in res_col.uncertain_joints
    assert "left_wrist" in res_col.uncertain_joints


def test_missing_wrist_and_ankle_preserve_missing_state():
    validator = AnatomicalValidator()
    kps = _make_planche_keypoints("full")
    for missing_name in ("left_wrist", "right_wrist", "left_ankle", "right_ankle"):
        kps[missing_name] = KeypointData(x=0.0, y=0.0, confidence=0.05, name=missing_name, visible=False)

    res = validator.validate_frame(kps, side_view=True)
    assert res.missing_wrist_detected is True
    assert res.missing_ankle_detected is True
    assert res.is_valid is False
    for missing_name in ("left_wrist", "right_wrist", "left_ankle", "right_ankle"):
        assert missing_name in res.missing_keypoints
        assert res.joint_statuses[missing_name].reliability == JointReliability.MISSING
        # Must NOT invent coordinates
        assert res.joint_statuses[missing_name].x == 0.0
        assert res.joint_statuses[missing_name].y == 0.0


def test_disconnected_chains_and_temporal_consistency():
    seq_val = AnatomicalSequenceValidator(side_view=True)

    f1 = _make_planche_keypoints("full")
    r1 = seq_val.step(f1, frame_index=0)
    assert r1.is_valid is True
    assert r1.temporal_consistent is True

    # Frame 2: left_knee suddenly teleports onto previous frame's left_elbow
    f2 = _make_planche_keypoints("full")
    f2["left_knee"] = KeypointData(
        x=f1["left_elbow"].x + 3.0,
        y=f1["left_elbow"].y + 2.0,
        confidence=0.72,
        name="left_knee",
        visible=True,
    )
    r2 = seq_val.step(f2, frame_index=1)
    assert r2.temporal_consistent is False
    assert r2.knee_elbow_swap_detected is True
    assert "left_knee" in r2.uncertain_joints

    summary = seq_val.summarize()
    assert summary["evaluatedFrames"] == 2
    assert summary["kneeElbowSwapFrames"] == 1
    assert summary["temporalInconsistentFrames"] == 1


def test_numpy_and_pose_keypoints_inputs_supported():
    validator = AnatomicalValidator()
    kps = _make_planche_keypoints("full")

    arr = np.zeros((17, 3), dtype=np.float32)
    for idx, name in enumerate(COCO_KEYPOINTS):
        arr[idx] = [kps[name].x, kps[name].y, kps[name].confidence]

    res_np = validator.validate_frame(arr, side_view=True)
    assert res_np.is_valid is True

    pose_obj = PoseKeypoints(keypoints=kps, bounding_box=[180, 220, 600, 390], detection_confidence=0.93)
    res_pose = validator.validate_frame(pose_obj, side_view=True)
    assert res_pose.is_valid is True
