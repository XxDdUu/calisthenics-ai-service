"""
Reproducible YOLOv8n-Pose Fine-Tuning Pipeline for Horizontal Side-View Planche.

Design & Safety Guarantees:
1. Uses pretrained `yolov8n-pose.pt` weights via transfer learning (never trains from scratch).
2. Preserves the General Pose Model weights (`models/yolov8n-pose.pt` / `models/general/yolov8n-pose.pt`)
   byte-for-byte unchanged, verified via pre/post SHA-256 checksums.
3. Validates the COCO-17 dataset (`datasets/planche/planche.yaml`) before launching training
   and refuses to claim successful fine-tuning when the dataset is empty or invalid.
4. Checks GPU/MPS/CPU availability cleanly without machine-specific hardcoded paths.
5. Saves checkpoints and exports `best.pt` + reproducible `training_manifest.json`
   to `models/specialized/planche/`.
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
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.prepare_planche_dataset import validate_yolo_pose_dataset

logger = logging.getLogger(__name__)


@dataclass
class PlancheTrainingConfig:
    """Reproducible hyperparameter & path configuration for Planche YOLOv8n-Pose fine-tuning."""

    base_weights: str = "yolov8n-pose.pt"
    data_yaml: str = "datasets/planche/planche.yaml"
    output_model_path: str = "models/specialized/planche/best.pt"
    project_dir: str = "runs/pose"
    run_name: str = "planche_yolov8n_pose"

    # Core Section 5 hyperparameters
    imgsz: int = 960
    epochs: int = 100
    batch: int = 16
    optimizer: str = "AdamW"
    lr0: float = 0.001
    weight_decay: float = 0.0005
    patience: int = 20

    # Reproducibility & compute
    seed: int = 42
    workers: int = 4
    device: str = "auto"
    require_gpu: bool = False
    save_period: int = 10
    pretrained: bool = True

    # Pose-safe augmentations for horizontal side-view Planche
    fliplr: float = 0.5       # Left/right camera profile symmetry (paired with flip_idx in planche.yaml)
    flipud: float = 0.0       # Never invert vertically (would corrupt gravity/support orientation)
    degrees: float = 10.0     # Mild camera tilt tolerance
    scale: float = 0.35
    translate: float = 0.10
    mosaic: float = 0.2       # Low mosaic so full horizontal body chains stay intact at 960px
    close_mosaic: int = 15

    def validate(self) -> None:
        if not self.pretrained:
            raise ValueError("Transfer learning is required (`pretrained=True`); training from scratch is disallowed.")
        if str(self.base_weights).strip().lower().endswith((".yaml", ".yml")):
            raise ValueError(
                f"Base weights '{self.base_weights}' points to an architecture YAML. "
                "Provide pretrained `.pt` weights (e.g. yolov8n-pose.pt) for transfer learning."
            )
        if self.imgsz < 320 or self.imgsz % 32 != 0:
            raise ValueError(f"imgsz must be a multiple of 32 and >= 320, got {self.imgsz}.")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}.")
        if self.batch < 1:
            raise ValueError(f"batch must be >= 1, got {self.batch}.")
        if self.lr0 <= 0.0:
            raise ValueError(f"lr0 must be > 0, got {self.lr0}.")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}.")
        if self.patience < 1:
            raise ValueError(f"patience must be >= 1, got {self.patience}.")


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def inspect_compute_environment() -> Dict[str, Any]:
    """Check PyTorch CUDA / MPS / CPU availability without machine-specific paths."""
    env_info: Dict[str, Any] = {
        "torch_version": None,
        "cuda_available": False,
        "cuda_device_count": 0,
        "cuda_devices": [],
        "mps_available": False,
    }
    try:
        import torch

        env_info["torch_version"] = torch.__version__
        cuda_ok = bool(torch.cuda.is_available())
        env_info["cuda_available"] = cuda_ok
        if cuda_ok:
            count = int(torch.cuda.device_count())
            env_info["cuda_device_count"] = count
            env_info["cuda_devices"] = [
                {
                    "index": i,
                    "name": torch.cuda.get_device_name(i),
                }
                for i in range(count)
            ]
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        env_info["mps_available"] = bool(mps_backend and mps_backend.is_available())
    except Exception as exc:
        env_info["error"] = str(exc)

    return env_info


def resolve_training_device(requested_device: str = "auto", require_gpu: bool = False) -> str:
    """Resolve training device (`0` for first CUDA GPU, `mps`, or `cpu`)."""
    env = inspect_compute_environment()
    cuda_ok = bool(env.get("cuda_available"))
    mps_ok = bool(env.get("mps_available"))

    req = (requested_device or "auto").strip().lower()
    if req in ("", "auto"):
        if cuda_ok:
            return "0"
        if mps_ok:
            return "mps"
        if require_gpu:
            raise RuntimeError("GPU required (--require-gpu), but neither CUDA nor MPS is available.")
        logger.warning("No CUDA/MPS GPU detected; falling back to 'cpu' for training.")
        return "cpu"

    if req.isdigit() or req.startswith("cuda"):
        if not cuda_ok:
            if require_gpu:
                raise RuntimeError(f"Requested CUDA device '{requested_device}', but CUDA is unavailable.")
            logger.warning("Requested '%s' but CUDA is unavailable; falling back to 'cpu'.", requested_device)
            return "cpu"
        return requested_device

    if req == "mps":
        if not mps_ok:
            if require_gpu:
                raise RuntimeError("Requested 'mps', but Apple MPS backend is unavailable.")
            logger.warning("Requested 'mps' but MPS is unavailable; falling back to 'cpu'.")
            return "cpu"
        return "mps"

    if req == "cpu" and require_gpu:
        raise RuntimeError("Cannot combine --device cpu with --require-gpu.")

    return requested_device


def resolve_base_weights_path(base_weights: str) -> Path:
    """
    Locate existing local pretrained YOLOv8n-Pose base weights without modifying them.
    Checks:
      1. Explicit path (absolute or CWD-relative)
      2. `models/general/<basename>`
      3. `models/<basename>`
    """
    candidate = Path(base_weights)
    if candidate.is_file():
        return candidate.resolve()

    repo_rel = (PROJECT_ROOT / base_weights).resolve()
    if repo_rel.is_file():
        return repo_rel

    general_candidate = (PROJECT_ROOT / "models" / "general" / candidate.name).resolve()
    if general_candidate.is_file():
        return general_candidate

    models_candidate = (PROJECT_ROOT / "models" / candidate.name).resolve()
    if models_candidate.is_file():
        return models_candidate

    raise FileNotFoundError(
        f"Pretrained base weights '{base_weights}' not found locally "
        f"(checked '{general_candidate}' and '{models_candidate}')."
    )


def prepare_runtime_dataset_yaml(yaml_path: Path, output_dir: Path) -> Path:
    """
    Write a resolved copy of `planche.yaml` into the run folder with an absolute `path`
    so Ultralytics resolves `datasets/planche` identically regardless of working directory.
    """
    yaml_path = Path(yaml_path).resolve()
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    raw_root = Path(cfg.get("path", "."))
    if not raw_root.is_absolute():
        repo_rel = (PROJECT_ROOT / raw_root).resolve()
        yaml_rel = (yaml_path.parent / raw_root).resolve()
        resolved_root = repo_rel if repo_rel.exists() else yaml_rel
    else:
        resolved_root = raw_root

    cfg["path"] = str(resolved_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_yaml_path = output_dir / "planche_resolved.yaml"
    with open(resolved_yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return resolved_yaml_path


def run_planche_training(
    config: PlancheTrainingConfig,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """
    Validate environment, base weights, and Planche dataset, then run YOLOv8n-Pose fine-tuning.

    Never modifies the General Model weights file and never claims success if the dataset
    is empty or unavailable.
    """
    config.validate()
    set_reproducible_seed(config.seed)

    compute_env = inspect_compute_environment()
    resolved_device = resolve_training_device(config.device, require_gpu=config.require_gpu)

    yaml_path = Path(config.data_yaml)
    if not yaml_path.is_absolute():
        yaml_path = (PROJECT_ROOT / yaml_path).resolve()

    base_weights_path = resolve_base_weights_path(config.base_weights)
    output_model_path = Path(config.output_model_path)
    if not output_model_path.is_absolute():
        output_model_path = (PROJECT_ROOT / output_model_path).resolve()

    if base_weights_path.resolve() == output_model_path.resolve():
        raise ValueError(
            f"output_model_path ('{output_model_path}') must not overwrite base General Model weights ('{base_weights_path}')."
        )

    base_sha256_before = compute_file_sha256(base_weights_path)
    dataset_report = validate_yolo_pose_dataset(yaml_path)

    project_dir = Path(config.project_dir)
    if not project_dir.is_absolute():
        project_dir = (PROJECT_ROOT / project_dir).resolve()
    run_dir = project_dir / config.run_name

    summary: Dict[str, Any] = {
        "status": "PENDING",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(config),
        "resolved_device": resolved_device,
        "compute_environment": compute_env,
        "base_weights_path": str(base_weights_path),
        "base_weights_sha256": base_sha256_before,
        "output_model_path": str(output_model_path),
        "dataset_validation": dataset_report.to_dict(),
    }

    if not dataset_report.ready_for_training:
        summary["status"] = "DATASET_UNAVAILABLE"
        summary["message"] = (
            "Planche dataset is empty or failed validation; fine-tuning was NOT executed. "
            "Annotate side-view Planche frames into datasets/planche/ and re-run."
        )
        logger.warning(summary["message"])
        return summary

    if dry_run:
        summary["status"] = "DRY_RUN_READY"
        summary["message"] = "Configuration, base weights, compute device, and dataset validated successfully (dry-run)."
        return summary

    from ultralytics import YOLO

    run_dir.mkdir(parents=True, exist_ok=True)

    # Copy base weights to an isolated staging file so Ultralytics never mutates the General Model file
    staged_base_weights = run_dir / "staged_base_yolov8n_pose.pt"
    shutil.copy2(str(base_weights_path), str(staged_base_weights))

    resolved_data_yaml = prepare_runtime_dataset_yaml(yaml_path, run_dir)
    with open(run_dir / "resolved_train_config.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    model = YOLO(str(staged_base_weights))
    if getattr(model, "task", None) != "pose":
        raise ValueError(f"Expected YOLO pose model, got task='{getattr(model, 'task', None)}'.")

    logger.info(
        "Starting Planche YOLOv8n-Pose fine-tuning: epochs=%d imgsz=%d batch=%d optimizer=%s lr0=%s device=%s",
        config.epochs,
        config.imgsz,
        config.batch,
        config.optimizer,
        config.lr0,
        resolved_device,
    )

    train_results = model.train(
        data=str(resolved_data_yaml),
        epochs=config.epochs,
        imgsz=config.imgsz,
        batch=config.batch,
        optimizer=config.optimizer,
        lr0=config.lr0,
        weight_decay=config.weight_decay,
        patience=config.patience,
        seed=config.seed,
        deterministic=True,
        pretrained=True,
        device=resolved_device,
        workers=config.workers,
        project=str(project_dir),
        name=config.run_name,
        exist_ok=True,
        save=True,
        save_period=config.save_period,
        fliplr=config.fliplr,
        flipud=config.flipud,
        degrees=config.degrees,
        scale=config.scale,
        translate=config.translate,
        mosaic=config.mosaic,
        close_mosaic=config.close_mosaic,
    )

    # Verify General Model weights were NOT modified
    base_sha256_after = compute_file_sha256(base_weights_path)
    if base_sha256_after != base_sha256_before:
        raise RuntimeError(
            "CRITICAL: General Model weights checksum changed during training! "
            f"Before={base_sha256_before}, After={base_sha256_after}"
        )

    save_dir = Path(getattr(train_results, "save_dir", run_dir))
    best_ckpt = save_dir / "weights" / "best.pt"
    last_ckpt = save_dir / "weights" / "last.pt"
    chosen_ckpt = best_ckpt if best_ckpt.is_file() else last_ckpt
    if not chosen_ckpt.is_file():
        raise RuntimeError(f"Training completed but checkpoint was not found under '{save_dir / 'weights'}'.")

    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(chosen_ckpt), str(output_model_path))

    summary["status"] = "COMPLETED"
    summary["run_save_dir"] = str(save_dir)
    summary["exported_weights_path"] = str(output_model_path)
    summary["exported_weights_sha256"] = compute_file_sha256(output_model_path)
    summary["general_model_preserved"] = True

    manifest_out = output_model_path.parent / "training_manifest.json"
    with open(manifest_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("Exported fine-tuned Planche model to '%s'", output_model_path)
    return summary


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fine-tune dedicated YOLOv8n-Pose model for Horizontal Side-View Planche"
    )
    parser.add_argument("--base-weights", type=str, default="yolov8n-pose.pt", help="Pretrained YOLOv8n-Pose weights")
    parser.add_argument("--data", type=str, default="datasets/planche/planche.yaml", help="Path to planche.yaml")
    parser.add_argument(
        "--output-weights",
        type=str,
        default="models/specialized/planche/best.pt",
        help="Destination path for fine-tuned Planche best.pt",
    )
    parser.add_argument("--project", type=str, default="runs/pose", help="Ultralytics training project directory")
    parser.add_argument("--name", type=str, default="planche_yolov8n_pose", help="Training run name")
    parser.add_argument("--imgsz", type=int, default=960, help="Training image size (default: 960)")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs (default: 100)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--optimizer", type=str, default="AdamW", help="Optimizer (default: AdamW)")
    parser.add_argument("--lr0", type=float, default=0.001, help="Initial learning rate (default: 0.001)")
    parser.add_argument("--weight-decay", type=float, default=0.0005, help="Weight decay (default: 0.0005)")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience (default: 20)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--workers", type=int, default=4, help="Dataloader workers (default: 4)")
    parser.add_argument("--device", type=str, default="auto", help="Compute device: auto, cpu, 0, cuda:0, mps")
    parser.add_argument("--require-gpu", action="store_true", help="Fail immediately if no GPU is available")
    parser.add_argument("--save-period", type=int, default=10, help="Save periodic checkpoint every N epochs")
    parser.add_argument("--dry-run", action="store_true", help="Validate config, GPU, base weights & dataset without training")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    parser = _build_cli()
    args = parser.parse_args(argv)

    cfg = PlancheTrainingConfig(
        base_weights=args.base_weights,
        data_yaml=args.data,
        output_model_path=args.output_weights,
        project_dir=args.project,
        run_name=args.name,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        optimizer=args.optimizer,
        lr0=args.lr0,
        weight_decay=args.weight_decay,
        patience=args.patience,
        seed=args.seed,
        workers=args.workers,
        device=args.device,
        require_gpu=args.require_gpu,
        save_period=args.save_period,
    )

    result = run_planche_training(cfg, dry_run=args.dry_run)
    print(json.dumps(result, indent=2))
    if result["status"] in ("COMPLETED", "DRY_RUN_READY"):
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
