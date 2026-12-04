"""
Dataset preparation, COCO-to-YOLO conversion, group-safe splitting, and validation
for Side-View Planche YOLOv8-Pose fine-tuning.

Key guarantees:
- Strictly uses the standard COCO 17-keypoint topology (kpt_shape = [17, 3]).
- Splits data by athlete_id or video_id (NEVER randomly by individual frames)
  to prevent frame-level data leakage between train, val, and test sets.
- Never fabricates synthetic training images or fake annotations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import shutil
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger(__name__)

COCO_17_NAMES: Tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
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

EXPECTED_FLIP_IDX: List[int] = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]

PLANCHE_PROGRESSIONS: Tuple[str, ...] = (
    "tuck_planche",
    "adv_tuck_planche",
    "straddle_planche",
    "full_planche",
    "planche_lean",
    "planche_pushup",
)

IMAGE_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
VIDEO_EXTENSIONS: Tuple[str, ...] = (".mp4", ".mov", ".avi", ".mkv", ".webm")


@dataclass
class SplitSummary:
    split: str
    num_images: int
    num_labels: int
    matched_pairs: int
    missing_labels: List[str] = field(default_factory=list)
    orphan_labels: List[str] = field(default_factory=list)
    invalid_label_files: List[str] = field(default_factory=list)
    groups: List[str] = field(default_factory=list)


@dataclass
class DatasetValidationReport:
    dataset_root: str
    yaml_path: str
    yaml_valid: bool
    ready_for_training: bool
    ready_for_evaluation: bool
    leakage_detected: bool
    overlapping_groups: Dict[str, List[str]] = field(default_factory=dict)
    splits: Dict[str, SplitSummary] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def sanitize_token(value: str) -> str:
    """Normalize an identifier token so `__` remains reserved as the field separator."""
    cleaned = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in str(value).strip())
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_") or "unknown"


def extract_group_id_from_stem(
    stem: str,
    manifest_groups: Optional[Dict[str, str]] = None,
) -> str:
    """
    Resolve the leakage-prevention group key (`athlete_id` or `video_id`) for an image stem.

    Naming convention produced by `extract_frames_from_videos`:
        `{athlete_id}__{video_id}__{progression}__f{frame_idx:06d}`
    Fallback conventions supported:
        - `{video_id}__frame_{idx}` -> `{video_id}`
        - `{video_id}_frame_{idx}`  -> `{video_id}`
        - `{video_id}_f{digits}`    -> `{video_id}`
    """
    if manifest_groups and stem in manifest_groups:
        return manifest_groups[stem]

    if "__" in stem:
        parts = [p for p in stem.split("__") if p]
        if parts:
            # First segment is athlete_id when present, or video_id otherwise
            return parts[0]

    lower = stem.lower()
    for marker in ("_frame_", "-frame-", "_frm_"):
        idx = lower.rfind(marker)
        if idx > 0:
            return stem[:idx]

    # Check trailing `_f000123` pattern
    idx_f = lower.rfind("_f")
    if idx_f > 0 and stem[idx_f + 2 :].isdigit():
        return stem[:idx_f]

    return stem


def extract_frames_from_videos(
    videos_dir: Path,
    output_images_dir: Path,
    sample_fps: float = 3.0,
    metadata_json: Optional[Path] = None,
    min_blur_laplacian: float = 0.0,
) -> List[Dict[str, Any]]:
    """
    Extract candidate annotation frames from raw side-view Planche videos while preserving
    `athlete_id`, `video_id`, and `progression` provenance in filenames and `frame_manifest.json`.
    """
    videos_dir = Path(videos_dir)
    output_images_dir = Path(output_images_dir)
    output_images_dir.mkdir(parents=True, exist_ok=True)

    video_meta_map: Dict[str, Dict[str, Any]] = {}
    if metadata_json and Path(metadata_json).exists():
        with open(metadata_json, "r", encoding="utf-8") as f:
            loaded = json.load(f)
            if isinstance(loaded, dict):
                video_meta_map = loaded

    video_files = sorted(
        p for p in videos_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    manifest_records: List[Dict[str, Any]] = []

    for video_path in video_files:
        rel_key = video_path.name
        meta = video_meta_map.get(rel_key) or video_meta_map.get(video_path.stem) or {}
        video_id = sanitize_token(meta.get("video_id") or video_path.stem)
        athlete_id = sanitize_token(meta.get("athlete_id") or video_id)
        progression = sanitize_token(meta.get("progression") or _infer_progression_from_name(video_path.stem))
        camera_view = str(meta.get("camera_view") or "side_90deg")
        lighting = str(meta.get("lighting") or "normal")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.warning("Skipping unreadable video file: %s", video_path)
            continue

        orig_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if orig_fps <= 0.0:
            orig_fps = 30.0
        step = max(1, int(round(orig_fps / max(0.1, sample_fps))))

        frame_idx = 0
        saved_for_video = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            if frame_idx % step == 0:
                if min_blur_laplacian > 0.0:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                    if sharpness < min_blur_laplacian:
                        frame_idx += 1
                        continue

                stem = f"{athlete_id}__{video_id}__{progression}__f{frame_idx:06d}"
                out_file = output_images_dir / f"{stem}.jpg"
                ok = cv2.imwrite(str(out_file), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                if ok:
                    saved_for_video += 1
                    manifest_records.append(
                        {
                            "stem": stem,
                            "filename": out_file.name,
                            "source_video": str(video_path),
                            "video_id": video_id,
                            "athlete_id": athlete_id,
                            "group_id": athlete_id if athlete_id != "unknown" else video_id,
                            "progression": progression,
                            "camera_view": camera_view,
                            "lighting": lighting,
                            "frame_index": frame_idx,
                            "timestamp_sec": round(frame_idx / orig_fps, 3),
                        }
                    )
            frame_idx += 1

        cap.release()
        logger.info("Extracted %d frames from %s (group=%s)", saved_for_video, video_path.name, athlete_id)

    manifest_path = output_images_dir / "frame_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_records, f, indent=2)

    return manifest_records


def _infer_progression_from_name(name: str) -> str:
    lower = name.lower().replace("-", "_")
    if "adv_tuck" in lower or "advanced_tuck" in lower:
        return "adv_tuck_planche"
    if "tuck" in lower:
        return "tuck_planche"
    if "straddle" in lower:
        return "straddle_planche"
    if "pushup" in lower or "push_up" in lower:
        return "planche_pushup"
    if "lean" in lower:
        return "planche_lean"
    if "full" in lower:
        return "full_planche"
    return "planche"


def convert_coco_keypoints_to_yolo(
    coco_json_path: Path,
    output_labels_dir: Path,
    person_category_ids: Optional[Set[int]] = None,
) -> int:
    """
    Convert standard COCO Keypoints JSON annotations (e.g. exported from CVAT, Label Studio,
    or Roboflow) into Ultralytics YOLO-Pose `.txt` label files with 17 keypoints.

    Each output line follows Ultralytics YOLO-Pose format:
        `0 cx cy w h x1 y1 v1 x2 y2 v2 ... x17 y17 v17`
    where coordinates are normalized to [0, 1] and visibility `v` is in {0, 1, 2}.
    """
    coco_json_path = Path(coco_json_path)
    output_labels_dir = Path(output_labels_dir)
    output_labels_dir.mkdir(parents=True, exist_ok=True)

    with open(coco_json_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images_by_id: Dict[int, Dict[str, Any]] = {
        int(img["id"]): img for img in coco.get("images", [])
    }

    if person_category_ids is None:
        categories = coco.get("categories", [])
        inferred_ids = {
            int(cat["id"])
            for cat in categories
            if str(cat.get("name", "")).lower() in ("person", "athlete", "planche")
            or len(cat.get("keypoints", [])) == 17
        }
        person_category_ids = inferred_ids or {1}

    anns_by_image: Dict[int, List[Dict[str, Any]]] = {img_id: [] for img_id in images_by_id}
    for ann in coco.get("annotations", []):
        if ann.get("iscrowd", 0):
            continue
        cat_id = int(ann.get("category_id", 1))
        if cat_id not in person_category_ids:
            continue
        img_id = int(ann["image_id"])
        if img_id in anns_by_image:
            anns_by_image[img_id].append(ann)

    written_count = 0
    for img_id, img_info in images_by_id.items():
        width = float(img_info.get("width", 0))
        height = float(img_info.get("height", 0))
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image dimensions ({width}x{height}) for image_id={img_id}")

        file_name = Path(img_info["file_name"]).name
        stem = Path(file_name).stem
        lines: List[str] = []

        for ann in anns_by_image.get(img_id, []):
            bbox = ann.get("bbox")
            kpts = ann.get("keypoints")
            if not bbox or len(bbox) != 4:
                raise ValueError(f"Annotation id={ann.get('id')} missing valid [x, y, w, h] bbox.")
            if not kpts or len(kpts) != 51:
                raise ValueError(
                    f"Annotation id={ann.get('id')} must contain exactly 51 keypoint values (17x3), got {len(kpts) if kpts else 0}."
                )

            bx, by, bw, bh = [float(v) for v in bbox]
            if bw <= 0 or bh <= 0:
                continue

            cx = max(0.0, min(1.0, (bx + bw / 2.0) / width))
            cy = max(0.0, min(1.0, (by + bh / 2.0) / height))
            nw = max(0.0, min(1.0, bw / width))
            nh = max(0.0, min(1.0, bh / height))

            tokens = ["0", f"{cx:.6f}", f"{cy:.6f}", f"{nw:.6f}", f"{nh:.6f}"]
            for kp_idx in range(17):
                kx = float(kpts[kp_idx * 3])
                ky = float(kpts[kp_idx * 3 + 1])
                kv = int(kpts[kp_idx * 3 + 2])
                if kv <= 0:
                    tokens.extend(["0.000000", "0.000000", "0"])
                else:
                    vis_code = 1 if kv == 1 else 2
                    nx = max(0.0, min(1.0, kx / width))
                    ny = max(0.0, min(1.0, ky / height))
                    tokens.extend([f"{nx:.6f}", f"{ny:.6f}", str(vis_code)])

            lines.append(" ".join(tokens))

        label_file = output_labels_dir / f"{stem}.txt"
        with open(label_file, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        written_count += 1

    return written_count


def split_dataset_by_group(
    source_images_dir: Path,
    source_labels_dir: Path,
    output_dataset_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    manifest_path: Optional[Path] = None,
    copy_files: bool = True,
) -> Dict[str, List[str]]:
    """
    Split annotated image+label pairs into `train`, `val`, and `test` sets grouped strictly
    by `athlete_id` or `video_id` so frames from the same video/athlete never cross splits.

    Returns a mapping `{"train": [...group_ids...], "val": [...], "test": [...]}`.
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-3 or min(train_ratio, val_ratio, test_ratio) < 0.0:
        raise ValueError(
            f"Split ratios must be non-negative and sum to 1.0; got ({train_ratio}, {val_ratio}, {test_ratio})."
        )

    source_images_dir = Path(source_images_dir)
    source_labels_dir = Path(source_labels_dir)
    output_dataset_dir = Path(output_dataset_dir)

    manifest_groups: Dict[str, str] = {}
    if manifest_path is None:
        candidate_manifest = source_images_dir / "frame_manifest.json"
        if candidate_manifest.exists():
            manifest_path = candidate_manifest

    if manifest_path and Path(manifest_path).exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            records = json.load(f)
            for rec in records:
                stem = rec.get("stem") or Path(rec.get("filename", "")).stem
                grp = rec.get("group_id") or rec.get("athlete_id") or rec.get("video_id")
                if stem and grp:
                    manifest_groups[str(stem)] = str(grp)

    # Collect valid annotated pairs
    grouped_items: Dict[str, List[Tuple[Path, Path]]] = {}
    for img_path in sorted(source_images_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        lbl_path = source_labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            logger.warning("Skipping unannotated image (missing label): %s", img_path.name)
            continue
        group_id = extract_group_id_from_stem(img_path.stem, manifest_groups=manifest_groups)
        grouped_items.setdefault(group_id, []).append((img_path, lbl_path))

    all_groups = sorted(grouped_items.keys())
    if not all_groups:
        raise ValueError(
            f"No annotated (image, label) pairs found in '{source_images_dir}' and '{source_labels_dir}'."
        )

    rng = random.Random(seed)
    shuffled_groups = list(all_groups)
    rng.shuffle(shuffled_groups)

    n_groups = len(shuffled_groups)
    if n_groups >= 3:
        n_val = max(1, int(round(n_groups * val_ratio))) if val_ratio > 0 else 0
        n_test = max(1, int(round(n_groups * test_ratio))) if test_ratio > 0 else 0
        while n_val + n_test >= n_groups:
            if n_test > n_val and n_test > 1:
                n_test -= 1
            elif n_val > 1:
                n_val -= 1
            else:
                break
        n_train = n_groups - n_val - n_test
    elif n_groups == 2:
        n_train, n_val, n_test = 1, 1, 0
    else:
        n_train, n_val, n_test = 1, 0, 0

    split_groups: Dict[str, List[str]] = {
        "train": sorted(shuffled_groups[:n_train]),
        "val": sorted(shuffled_groups[n_train : n_train + n_val]),
        "test": sorted(shuffled_groups[n_train + n_val :]),
    }

    # Verify strict mutual exclusivity across splits
    assert set(split_groups["train"]).isdisjoint(split_groups["val"])
    assert set(split_groups["train"]).isdisjoint(split_groups["test"])
    assert set(split_groups["val"]).isdisjoint(split_groups["test"])

    transfer_fn = shutil.copy2 if copy_files else shutil.move
    for split_name, grp_list in split_groups.items():
        img_out = output_dataset_dir / "images" / split_name
        lbl_out = output_dataset_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for grp in grp_list:
            for img_src, lbl_src in grouped_items[grp]:
                transfer_fn(str(img_src), str(img_out / img_src.name))
                transfer_fn(str(lbl_src), str(lbl_out / lbl_src.name))

    split_manifest_path = output_dataset_dir / "split_manifest.json"
    with open(split_manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": seed,
                "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
                "group_splits": split_groups,
                "counts": {
                    split_name: sum(len(grouped_items[g]) for g in grp_list)
                    for split_name, grp_list in split_groups.items()
                },
            },
            f,
            indent=2,
        )

    return split_groups


def validate_yolo_pose_label_file(label_path: Path, num_keypoints: int = 17) -> List[str]:
    """Validate a single YOLO-Pose `.txt` label file for COCO-17 formatting and value ranges."""
    errors: List[str] = []
    expected_tokens = 5 + num_keypoints * 3

    try:
        content = Path(label_path).read_text(encoding="utf-8").strip()
    except Exception as exc:
        return [f"Could not read label file '{label_path.name}': {exc}"]

    if not content:
        return [f"Empty label file '{label_path.name}' (no annotated instances)."]

    for line_no, raw_line in enumerate(content.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != expected_tokens:
            errors.append(
                f"{label_path.name}:{line_no} expected {expected_tokens} tokens (class + bbox4 + {num_keypoints}x3), got {len(parts)}."
            )
            continue

        try:
            cls_id = int(parts[0])
            bbox = [float(x) for x in parts[1:5]]
        except ValueError:
            errors.append(f"{label_path.name}:{line_no} non-numeric class or bbox fields.")
            continue

        if cls_id != 0:
            errors.append(f"{label_path.name}:{line_no} expected person class_id=0, got {cls_id}.")

        cx, cy, bw, bh = bbox
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
            errors.append(
                f"{label_path.name}:{line_no} normalized bbox out of [0, 1] range: ({cx}, {cy}, {bw}, {bh})."
            )

        labeled_kpts = 0
        for kp_i in range(num_keypoints):
            base = 5 + kp_i * 3
            try:
                kx = float(parts[base])
                ky = float(parts[base + 1])
                kv = int(float(parts[base + 2]))
            except ValueError:
                errors.append(f"{label_path.name}:{line_no} keypoint {kp_i} has non-numeric values.")
                break

            if kv not in (0, 1, 2):
                errors.append(
                    f"{label_path.name}:{line_no} keypoint {kp_i} ({COCO_17_NAMES[kp_i]}) visibility={kv} not in {{0, 1, 2}}."
                )
            if kv > 0:
                labeled_kpts += 1
                if not (0.0 <= kx <= 1.0 and 0.0 <= ky <= 1.0):
                    errors.append(
                        f"{label_path.name}:{line_no} keypoint {kp_i} ({COCO_17_NAMES[kp_i]}) coords ({kx}, {ky}) outside [0, 1]."
                    )

        if labeled_kpts == 0:
            errors.append(f"{label_path.name}:{line_no} has 0 labeled keypoints (all v=0).")

    return errors


def validate_yolo_pose_dataset(yaml_path: Path) -> DatasetValidationReport:
    """
    Validate `planche.yaml`, directory layout, COCO-17 label integrity, and video/athlete
    group isolation across `train`, `val`, and `test`.
    """
    yaml_path = Path(yaml_path).resolve()
    errors: List[str] = []
    warnings: List[str] = []

    if not yaml_path.exists():
        return DatasetValidationReport(
            dataset_root=str(yaml_path.parent),
            yaml_path=str(yaml_path),
            yaml_valid=False,
            ready_for_training=False,
            ready_for_evaluation=False,
            leakage_detected=False,
            errors=[f"Dataset YAML configuration not found at '{yaml_path}'."],
        )

    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    raw_root = cfg.get("path", ".")
    root_candidate = Path(raw_root)
    if not root_candidate.is_absolute():
        # Support paths relative to repo root OR relative to the yaml parent directory
        repo_rel = (PROJECT_ROOT / root_candidate).resolve()
        yaml_rel = (yaml_path.parent / root_candidate).resolve()
        dataset_root = repo_rel if repo_rel.exists() else yaml_rel
    else:
        dataset_root = root_candidate

    kpt_shape = cfg.get("kpt_shape")
    if list(kpt_shape or []) != [17, 3]:
        errors.append(f"Expected kpt_shape=[17, 3] for COCO-17 pose schema, got {kpt_shape}.")

    flip_idx = cfg.get("flip_idx")
    if flip_idx is not None and list(flip_idx) != EXPECTED_FLIP_IDX:
        errors.append(f"Invalid flip_idx in {yaml_path.name}: expected {EXPECTED_FLIP_IDX}, got {flip_idx}.")

    names = cfg.get("names")
    if not isinstance(names, (dict, list)) or (isinstance(names, dict) and 0 not in names and "0" not in names):
        errors.append("Dataset YAML `names` must define class 0 ('person').")

    yaml_valid = len(errors) == 0

    splits_summary: Dict[str, SplitSummary] = {}
    groups_per_split: Dict[str, Set[str]] = {}

    for split_name in ("train", "val", "test"):
        rel_img_dir = cfg.get(split_name, f"images/{split_name}")
        img_dir = (dataset_root / rel_img_dir).resolve()
        # Infer matching labels directory by replacing 'images' segment with 'labels'
        rel_parts = list(Path(rel_img_dir).parts)
        if "images" in rel_parts:
            idx = rel_parts.index("images")
            rel_parts[idx] = "labels"
            lbl_dir = (dataset_root / Path(*rel_parts)).resolve()
        else:
            lbl_dir = (dataset_root / "labels" / split_name).resolve()

        if not img_dir.exists():
            errors.append(f"Missing {split_name} images directory: '{img_dir}'.")
        if not lbl_dir.exists():
            errors.append(f"Missing {split_name} labels directory: '{lbl_dir}'.")

        images_map: Dict[str, Path] = {}
        if img_dir.exists():
            for p in sorted(img_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                    images_map[p.stem] = p

        labels_map: Dict[str, Path] = {}
        if lbl_dir.exists():
            for p in sorted(lbl_dir.iterdir()):
                if p.is_file() and p.suffix.lower() == ".txt":
                    labels_map[p.stem] = p

        img_stems = set(images_map.keys())
        lbl_stems = set(labels_map.keys())
        matched = sorted(img_stems & lbl_stems)
        missing_lbls = sorted(img_stems - lbl_stems)
        orphan_lbls = sorted(lbl_stems - img_stems)

        invalid_files: List[str] = []
        for stem in matched:
            file_errs = validate_yolo_pose_label_file(labels_map[stem], num_keypoints=17)
            if file_errs:
                invalid_files.append(labels_map[stem].name)
                errors.extend(file_errs[:5])

        if missing_lbls:
            errors.append(
                f"Split '{split_name}' has {len(missing_lbls)} image(s) without labels (e.g. {missing_lbls[:3]})."
            )
        if orphan_lbls:
            warnings.append(
                f"Split '{split_name}' has {len(orphan_lbls)} orphan label file(s) without images."
            )

        split_groups_set = {extract_group_id_from_stem(s) for s in matched}
        groups_per_split[split_name] = split_groups_set

        splits_summary[split_name] = SplitSummary(
            split=split_name,
            num_images=len(images_map),
            num_labels=len(labels_map),
            matched_pairs=len(matched),
            missing_labels=missing_lbls,
            orphan_labels=orphan_lbls,
            invalid_label_files=invalid_files,
            groups=sorted(split_groups_set),
        )

    # Check group leakage across splits
    overlaps: Dict[str, List[str]] = {}
    for s1, s2 in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = sorted(groups_per_split.get(s1, set()) & groups_per_split.get(s2, set()))
        if shared:
            overlaps[f"{s1}__vs__{s2}"] = shared
            errors.append(
                f"Data leakage detected between '{s1}' and '{s2}': shared video/athlete group(s) {shared}."
            )

    leakage_detected = len(overlaps) > 0
    train_pairs = splits_summary["train"].matched_pairs if "train" in splits_summary else 0
    val_pairs = splits_summary["val"].matched_pairs if "val" in splits_summary else 0
    test_pairs = splits_summary["test"].matched_pairs if "test" in splits_summary else 0

    if train_pairs == 0 or val_pairs == 0:
        warnings.append(
            f"Dataset is not yet populated for training (train={train_pairs} pairs, val={val_pairs} pairs). "
            f"Collect and annotate side-view Planche videos before running fine-tuning."
        )
    if test_pairs == 0:
        warnings.append(
            "Held-out test split has 0 annotated samples (datasets/planche/images/test)."
        )

    ready_for_training = (
        yaml_valid
        and not leakage_detected
        and len(errors) == 0
        and train_pairs > 0
        and val_pairs > 0
    )
    ready_for_evaluation = (
        yaml_valid
        and not leakage_detected
        and len(errors) == 0
        and test_pairs > 0
    )

    return DatasetValidationReport(
        dataset_root=str(dataset_root),
        yaml_path=str(yaml_path),
        yaml_valid=yaml_valid,
        ready_for_training=ready_for_training,
        ready_for_evaluation=ready_for_evaluation,
        leakage_detected=leakage_detected,
        overlapping_groups=overlaps,
        splits=splits_summary,
        errors=errors,
        warnings=warnings,
    )


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Planche Side-View YOLOv8-Pose Dataset Preparation & Validation Pipeline"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. extract-frames
    p_ext = sub.add_parser("extract-frames", help="Sample frames from raw side-view Planche videos")
    p_ext.add_argument("--videos-dir", type=Path, required=True, help="Directory containing raw Planche videos")
    p_ext.add_argument("--output-dir", type=Path, required=True, help="Directory to write extracted JPG frames")
    p_ext.add_argument("--fps", type=float, default=3.0, help="Frame sampling rate (default: 3.0 FPS)")
    p_ext.add_argument("--metadata-json", type=Path, default=None, help="Optional per-video athlete/progression metadata JSON")
    p_ext.add_argument("--min-sharpness", type=float, default=0.0, help="Optional Laplacian variance blur threshold")

    # 2. convert-coco
    p_coco = sub.add_parser("convert-coco", help="Convert COCO-17 Keypoint JSON export to YOLO-Pose .txt labels")
    p_coco.add_argument("--coco-json", type=Path, required=True, help="Path to exported COCO keypoints JSON")
    p_coco.add_argument("--output-labels-dir", type=Path, required=True, help="Directory to write YOLO-Pose .txt labels")

    # 3. split
    p_split = sub.add_parser("split", help="Split annotated frames into train/val/test grouped by athlete/video")
    p_split.add_argument("--images-dir", type=Path, required=True, help="Staging directory of annotated images")
    p_split.add_argument("--labels-dir", type=Path, required=True, help="Staging directory of YOLO .txt labels")
    p_split.add_argument(
        "--dataset-dir",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "planche",
        help="Target dataset root (default: datasets/planche)",
    )
    p_split.add_argument("--train-ratio", type=float, default=0.70)
    p_split.add_argument("--val-ratio", type=float, default=0.15)
    p_split.add_argument("--test-ratio", type=float, default=0.15)
    p_split.add_argument("--seed", type=int, default=42)
    p_split.add_argument("--manifest", type=Path, default=None, help="Optional frame_manifest.json path")

    # 4. validate
    p_val = sub.add_parser("validate", help="Validate datasets/planche structure, labels, and split isolation")
    p_val.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "planche" / "planche.yaml",
        help="Path to planche.yaml",
    )

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    parser = _build_cli()
    args = parser.parse_args(argv)

    if args.command == "extract-frames":
        records = extract_frames_from_videos(
            videos_dir=args.videos_dir,
            output_images_dir=args.output_dir,
            sample_fps=args.fps,
            metadata_json=args.metadata_json,
            min_blur_laplacian=args.min_sharpness,
        )
        print(json.dumps({"extracted_frames": len(records), "output_dir": str(args.output_dir)}, indent=2))
        return 0

    if args.command == "convert-coco":
        count = convert_coco_keypoints_to_yolo(
            coco_json_path=args.coco_json,
            output_labels_dir=args.output_labels_dir,
        )
        print(json.dumps({"converted_label_files": count, "output_labels_dir": str(args.output_labels_dir)}, indent=2))
        return 0

    if args.command == "split":
        groups = split_dataset_by_group(
            source_images_dir=args.images_dir,
            source_labels_dir=args.labels_dir,
            output_dataset_dir=args.dataset_dir,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
            manifest_path=args.manifest,
        )
        print(json.dumps({"status": "ok", "group_splits": groups}, indent=2))
        return 0

    if args.command == "validate":
        report = validate_yolo_pose_dataset(args.data)
        print(json.dumps(report.to_dict(), indent=2))
        return 0 if (report.yaml_valid and not report.errors) else 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
