"""Unit and integration tests for Planche dataset preparation, training config, and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import pytest
import yaml

from app.pose.yolo_pose import COCO_KEYPOINTS
from app.schemas.analysis import KeypointData, PoseKeypoints
from evaluation.evaluate_planche import (
    COCO_OKS_SIGMAS,
    GroundTruthSample,
    compute_coco_oks,
    compute_oks_map,
    evaluate_predictions_against_gt,
    load_yolo_pose_test_samples,
    run_comparative_evaluation,
)
from training.prepare_planche_dataset import (
    convert_coco_keypoints_to_yolo,
    extract_frames_from_videos,
    split_dataset_by_group,
    validate_yolo_pose_dataset,
)
from training.train_planche import (
    PlancheTrainingConfig,
    compute_file_sha256,
    run_planche_training,
)


def _create_dummy_video(path: Path, num_frames: int = 9, fps: float = 3.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 240))
    for i in range(num_frames):
        frame = np.full((240, 320, 3), 40 + i * 5, dtype=np.uint8)
        cv2.rectangle(frame, (60, 80), (260, 170), (200, 180, 160), -1)
        writer.write(frame)
    writer.release()


def _make_realistic_gt_kpts_px() -> np.ndarray:
    """Return a `(17, 3)` `[x_px, y_px, v]` array on a `640x480` canvas."""
    pts = [
        (205.0, 236.0, 2),  # 0 nose
        (212.0, 230.0, 2),  # 1 left_eye
        (214.0, 231.0, 1),  # 2 right_eye
        (225.0, 232.0, 2),  # 3 left_ear
        (228.0, 233.0, 1),  # 4 right_ear
        (250.0, 250.0, 2),  # 5 left_shoulder
        (254.0, 252.0, 1),  # 6 right_shoulder
        (268.0, 308.0, 2),  # 7 left_elbow
        (272.0, 310.0, 1),  # 8 right_elbow
        (282.0, 365.0, 2),  # 9 left_wrist
        (286.0, 366.0, 1),  # 10 right_wrist
        (370.0, 255.0, 2),  # 11 left_hip
        (374.0, 257.0, 1),  # 12 right_hip
        (475.0, 256.0, 2),  # 13 left_knee
        (479.0, 258.0, 1),  # 14 right_knee
        (575.0, 255.0, 2),  # 15 left_ankle
        (579.0, 257.0, 1),  # 16 right_ankle
    ]
    return np.array(pts, dtype=np.float64)


def _write_yolo_pose_pair(
    images_dir: Path,
    labels_dir: Path,
    stem: str,
    kpts_px: np.ndarray,
    width: int = 640,
    height: int = 480,
) -> None:
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    img = np.full((height, width, 3), 30, dtype=np.uint8)
    cv2.imwrite(str(images_dir / f"{stem}.jpg"), img)

    cx, cy, bw, bh = 390.0 / width, 295.0 / height, 420.0 / width, 180.0 / height
    tokens = ["0", f"{cx:.6f}", f"{cy:.6f}", f"{bw:.6f}", f"{bh:.6f}"]
    for idx in range(17):
        nx = kpts_px[idx, 0] / width
        ny = kpts_px[idx, 1] / height
        v = int(kpts_px[idx, 2])
        tokens.extend([f"{nx:.6f}", f"{ny:.6f}", str(v)])
    (labels_dir / f"{stem}.txt").write_text(" ".join(tokens) + "\n", encoding="utf-8")


def test_repo_planche_yaml_schema_and_empty_state():
    report = validate_yolo_pose_dataset(Path("datasets/planche/planche.yaml"))
    assert report.yaml_valid is True
    assert report.leakage_detected is False
    assert report.errors == []
    assert report.ready_for_training is False  # No fabricated data in repo


def test_frame_extraction_coco_conversion_and_leakage_free_group_split(tmp_path: Path):
    raw_vids = tmp_path / "raw_videos"
    raw_vids.mkdir()
    for vid_name in ("ath1_tuck_planche.mp4", "ath2_straddle_planche.mp4", "ath3_full_planche.mp4", "ath4_planche_lean.mp4"):
        _create_dummy_video(raw_vids / vid_name, num_frames=6, fps=3.0)

    meta = {
        "ath1_tuck_planche.mp4": {"athlete_id": "athlete_01", "video_id": "vid_01", "progression": "tuck_planche"},
        "ath2_straddle_planche.mp4": {"athlete_id": "athlete_02", "video_id": "vid_02", "progression": "straddle_planche"},
        "ath3_full_planche.mp4": {"athlete_id": "athlete_03", "video_id": "vid_03", "progression": "full_planche"},
        "ath4_planche_lean.mp4": {"athlete_id": "athlete_04", "video_id": "vid_04", "progression": "planche_lean"},
    }
    meta_path = tmp_path / "meta.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    staged_imgs = tmp_path / "staged_images"
    records = extract_frames_from_videos(raw_vids, staged_imgs, sample_fps=3.0, metadata_json=meta_path)
    assert len(records) == 24

    # Build a synthetic COCO Keypoints JSON export for those extracted frames
    kpts_px = _make_realistic_gt_kpts_px()
    flat_kpts = []
    for i in range(17):
        flat_kpts.extend([float(kpts_px[i, 0] * 0.5), float(kpts_px[i, 1] * 0.5), int(kpts_px[i, 2])])

    coco_payload = {
        "categories": [{"id": 1, "name": "person", "keypoints": list(COCO_KEYPOINTS)}],
        "images": [
            {"id": idx + 1, "file_name": rec["filename"], "width": 320, "height": 240}
            for idx, rec in enumerate(records)
        ],
        "annotations": [
            {
                "id": idx + 1,
                "image_id": idx + 1,
                "category_id": 1,
                "bbox": [60.0, 80.0, 200.0, 90.0],
                "keypoints": flat_kpts,
                "num_keypoints": 17,
            }
            for idx in range(len(records))
        ],
    }
    coco_json = tmp_path / "annotations_coco.json"
    coco_json.write_text(json.dumps(coco_payload), encoding="utf-8")

    staged_lbls = tmp_path / "staged_labels"
    written = convert_coco_keypoints_to_yolo(coco_json, staged_lbls)
    assert written == 24

    # Group split across 4 athletes -> 2 train, 1 val, 1 test with zero frame leakage
    ds_root = tmp_path / "planche_ds"
    groups = split_dataset_by_group(
        source_images_dir=staged_imgs,
        source_labels_dir=staged_lbls,
        output_dataset_dir=ds_root,
        train_ratio=0.5,
        val_ratio=0.25,
        test_ratio=0.25,
        seed=42,
    )
    assert set(groups["train"]).isdisjoint(groups["val"])
    assert set(groups["train"]).isdisjoint(groups["test"])
    assert set(groups["val"]).isdisjoint(groups["test"])

    yaml_path = ds_root / "planche.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "path": str(ds_root),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "kpt_shape": [17, 3],
                "flip_idx": [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15],
                "names": {0: "person"},
            }
        ),
        encoding="utf-8",
    )

    val_rep = validate_yolo_pose_dataset(yaml_path)
    assert val_rep.ready_for_training is True
    assert val_rep.ready_for_evaluation is True
    assert val_rep.leakage_detected is False

    # Inject frame leakage deliberately (copy a train athlete frame into test) and verify detection
    leaked_img = next((ds_root / "images" / "train").glob("*.jpg"))
    leaked_lbl = (ds_root / "labels" / "train") / f"{leaked_img.stem}.txt"
    (ds_root / "images" / "test" / leaked_img.name).write_bytes(leaked_img.read_bytes())
    (ds_root / "labels" / "test" / leaked_lbl.name).write_text(leaked_lbl.read_text(encoding="utf-8"), encoding="utf-8")

    leak_rep = validate_yolo_pose_dataset(yaml_path)
    assert leak_rep.leakage_detected is True
    assert leak_rep.ready_for_training is False


def test_training_config_safeguards_and_general_model_preservation():
    cfg = PlancheTrainingConfig()
    assert cfg.base_weights == "yolov8n-pose.pt"
    assert cfg.imgsz == 960
    assert cfg.epochs == 100
    assert cfg.batch == 16
    assert cfg.optimizer == "AdamW"
    assert cfg.lr0 == pytest.approx(0.001)
    assert cfg.weight_decay == pytest.approx(0.0005)
    assert cfg.patience == 20
    cfg.validate()

    # Reject training from scratch (.yaml architecture or pretrained=False)
    with pytest.raises(ValueError, match="Transfer learning"):
        PlancheTrainingConfig(pretrained=False).validate()
    with pytest.raises(ValueError, match="architecture YAML"):
        PlancheTrainingConfig(base_weights="yolov8n-pose.yaml").validate()

    # Reject overwriting General Model weights
    with pytest.raises(ValueError, match="overwrite"):
        run_planche_training(
            PlancheTrainingConfig(
                base_weights="models/yolov8n-pose.pt",
                output_model_path="models/yolov8n-pose.pt",
            ),
            dry_run=True,
        )

    # Verify General Model SHA-256 checksum is untouched when dataset is empty
    gen_path = Path("models/yolov8n-pose.pt")
    sha_before = compute_file_sha256(gen_path)
    res = run_planche_training(cfg, dry_run=False)
    sha_after = compute_file_sha256(gen_path)
    assert res["status"] == "DATASET_UNAVAILABLE"
    assert sha_before == sha_after


def test_evaluation_metrics_confusion_and_report_generation(tmp_path: Path):
    gt_kpts = _make_realistic_gt_kpts_px()
    ds_root = tmp_path / "eval_ds"
    for split in ("train", "val"):
        (ds_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (ds_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    _write_yolo_pose_pair(ds_root / "images" / "test", ds_root / "labels" / "test", "ath9__v1__full__f000001", gt_kpts)
    _write_yolo_pose_pair(ds_root / "images" / "test", ds_root / "labels" / "test", "ath9__v1__full__f000002", gt_kpts)

    samples = load_yolo_pose_test_samples(ds_root / "images" / "test", ds_root / "labels" / "test")
    assert len(samples) == 2

    def _perfect_predictor(_img: np.ndarray) -> Tuple[bool, Optional[PoseKeypoints]]:
        kps = {
            COCO_KEYPOINTS[i]: KeypointData(
                x=float(gt_kpts[i, 0]),
                y=float(gt_kpts[i, 1]),
                confidence=0.95,
                name=COCO_KEYPOINTS[i],
                visible=True,
            )
            for i in range(17)
        }
        return True, PoseKeypoints(keypoints=kps, bounding_box=[180, 200, 600, 390], detection_confidence=0.96)

    perfect_metrics, _ = evaluate_predictions_against_gt(samples, _perfect_predictor, "perfect_model")
    assert perfect_metrics["mean_oks"] == pytest.approx(1.0, abs=1e-4)
    assert perfect_metrics["map50_95"] == pytest.approx(1.0, abs=1e-4)
    assert perfect_metrics["pck_at_0_2"] == pytest.approx(1.0, abs=1e-4)
    assert perfect_metrics["normalized_mean_error"] == pytest.approx(0.0, abs=1e-4)
    assert perfect_metrics["missing_keypoint_rate"] == pytest.approx(0.0, abs=1e-4)
    assert perfect_metrics["knee_elbow_confusion"]["confusion_rate"] == 0.0
    assert perfect_metrics["ankle_wrist_confusion"]["confusion_rate"] == 0.0

    def _swapped_and_missing_predictor(_img: np.ndarray) -> Tuple[bool, Optional[PoseKeypoints]]:
        kps: Dict[str, KeypointData] = {}
        for i in range(17):
            name = COCO_KEYPOINTS[i]
            kps[name] = KeypointData(
                x=float(gt_kpts[i, 0]),
                y=float(gt_kpts[i, 1]),
                confidence=0.90,
                name=name,
                visible=True,
            )
        # Swap left_knee (13) <-> left_elbow (7) and left_ankle (15) <-> left_wrist (9)
        kps["left_knee"].x, kps["left_elbow"].x = float(gt_kpts[7, 0]), float(gt_kpts[13, 0])
        kps["left_knee"].y, kps["left_elbow"].y = float(gt_kpts[7, 1]), float(gt_kpts[13, 1])
        kps["left_ankle"].x, kps["left_wrist"].x = float(gt_kpts[9, 0]), float(gt_kpts[15, 0])
        kps["left_ankle"].y, kps["left_wrist"].y = float(gt_kpts[9, 1]), float(gt_kpts[15, 1])
        # Mark right_wrist missing
        kps["right_wrist"] = KeypointData(x=0.0, y=0.0, confidence=0.05, name="right_wrist", visible=False)
        return True, PoseKeypoints(keypoints=kps, bounding_box=[180, 200, 600, 390], detection_confidence=0.88)

    flawed_metrics, _ = evaluate_predictions_against_gt(samples, _swapped_and_missing_predictor, "flawed_model")
    assert flawed_metrics["knee_elbow_confusion"]["confusion_rate"] > 0.0
    assert flawed_metrics["ankle_wrist_confusion"]["confusion_rate"] > 0.0
    assert flawed_metrics["missing_wrist_rate"] == pytest.approx(0.5)
    assert flawed_metrics["pck_at_0_2"] < 1.0

    # End-to-end comparative evaluation when Planche best.pt is absent -> PARTIAL_GENERAL_ONLY + saved artifacts
    yaml_path = ds_root / "planche.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "path": str(ds_root),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "kpt_shape": [17, 3],
                "names": {0: "person"},
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "eval_out"
    report = run_comparative_evaluation(
        data_yaml=yaml_path,
        general_weights="models/yolov8n-pose.pt",
        planche_weights=str(tmp_path / "untrained_planche.pt"),
        output_dir=out_dir,
        device="cpu",
    )
    assert report["status"] == "PARTIAL_GENERAL_ONLY"
    assert report["general_model"]["status"] == "EVALUATED"
    assert report["planche_model"]["status"] == "MODEL_UNAVAILABLE"
    assert (out_dir / "evaluation_report.json").is_file()
    assert (out_dir / "evaluation_summary.md").is_file()
    assert len(report["saved_visualizations"]) == 2
