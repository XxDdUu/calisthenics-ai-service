# Planche-Specific YOLOv8-Pose Fine-Tuning, Routing & Validation Guide

## 1. Overview & Architecture

Horizontal side-view Calisthenics **Planche** videos expose two systematic failure modes in generic COCO-pretrained pose detectors (`yolov8n-pose.pt`):

1. **Keypoint Swapping / Collapse**:
   - `knee` is mispredicted onto `elbow` (especially during Tuck Planche, Advanced Tuck Planche, and Planche Push-ups when knees tuck close to the support arms).
   - `ankle` is mispredicted onto `wrist` (or vice versa on low-light / floor-level shots).
2. **Missing Distal Keypoints**:
   - `wrist` (support base) and `ankle` (distal leg line) drop below confidence thresholds under foreshortening, parallettes occlusion, or harsh gym lighting.

To solve this without regressing other exercises or adding extra classification models, SKY uses **two independent COCO-17 YOLOv8n-Pose models** managed by `PoseModelRouter`:

```text
calisthenics-ai-service/
├── models/
│   ├── yolov8n-pose.pt                     # Preserved General YOLOv8n-Pose weights (unmodified)
│   ├── general/                            # Optional override location for General weights
│   └── specialized/
│       └── planche/
│           ├── best.pt                     # Fine-tuned Planche YOLOv8n-Pose checkpoint
│           └── training_manifest.json      # Reproducible training metadata & SHA-256 hashes
├── datasets/
│   └── planche/
│       ├── images/{train,val,test}/
│       ├── labels/{train,val,test}/
│       └── planche.yaml                    # COCO-17 Ultralytics pose dataset config
├── app/
│   ├── pose/
│   │   ├── yolo_pose.py                    # YOLOPoseEstimator (COCO-17 extraction & rendering)
│   │   └── model_router.py                 # Exercise-aware General vs Planche router
│   └── validation/
│       └── anatomical_validator.py         # Independent anatomical & temporal validator
├── training/
│   ├── prepare_planche_dataset.py          # Frame extraction, COCO->YOLO conversion, group split & validation
│   └── train_planche.py                    # Reproducible YOLOv8n-Pose transfer-learning pipeline
└── evaluation/
    └── evaluate_planche.py                 # Side-by-side General vs Planche benchmark & visualizations
```

---

## 2. Dataset Collection & Annotation Guidelines

> **Important**: No synthetic or fabricated training annotations are committed to `datasets/planche/`. Fine-tuning must only be run after real side-view Planche frames are collected and annotated.

### 2.1 Target Skills & Camera Conditions
Collect horizontal profile videos (~90° perpendicular side view, camera at hip/parallettes height) covering:
- **Tuck Planche** (`tuck_planche`)
- **Advanced Tuck Planche** (`adv_tuck_planche`)
- **Straddle Planche** (`straddle_planche`)
- **Full Planche** (`full_planche`)
- **Planche Lean** (`planche_lean`)
- **Planche Push-up / Pseudo Planche Push-up** (`planche_pushup`)

Prioritize hard cases:
- Frames where knees pass directly behind/near elbows (Tuck / Advanced Tuck transitions).
- Frames where feet/ankles hover close to hands/parallettes.
- Parallettes, wrist wraps, dark clothing, gym shadows, and partial contralateral limb occlusion.
- Both left-facing and right-facing athletes across diverse body types.

### 2.2 COCO-17 Keypoint & Visibility Rules
Keep the exact 17-keypoint COCO index order (`0..16`):

| Index | Joint | Index | Joint |
| :---: | :--- | :---: | :--- |
| `0` | `nose` | `9` | `left_wrist` |
| `1` | `left_eye` | `10` | `right_wrist` |
| `2` | `right_eye` | `11` | `left_hip` |
| `3` | `left_ear` | `12` | `right_hip` |
| `4` | `right_ear` | `13` | `left_knee` |
| `5` | `left_shoulder` | `14` | `right_knee` |
| `6` | `right_shoulder` | `15` | `left_ankle` |
| `7` | `left_elbow` | `16` | `right_ankle` |
| `8` | `right_elbow` | | |

Annotation rules for consistent anatomical left/right labeling:
1. **Anatomical side, never screen side**: Label the athlete's true anatomical left limb (`5, 7, 9, 11, 13, 15`) when their left side faces the camera, and true anatomical right limb (`6, 8, 10, 12, 14, 16`) when their right side faces the camera.
2. **Visibility flags (`v`)**:
   - `v = 2`: Joint is clearly visible.
   - `v = 1`: Joint is occluded (e.g. far-side knee/elbow hidden behind near-side limb) **and** its anatomical location can be reliably inferred.
   - `v = 0`: Joint is out of frame or completely indeterminate (set coordinates to `0 0 0`).
3. **Parallettes / floor wrist center**: Place `wrist` at the radiocarpal joint crease above the grip/floor, not on the base of the parallette stand.

### 2.3 Preparing & Splitting the Dataset (Zero Frame Leakage)

1. **Extract candidate frames from raw videos** (preserves `athlete_id` and `video_id` in filenames and `frame_manifest.json`):
   ```bash
   .venv/bin/python -m training.prepare_planche_dataset extract-frames \
     --videos-dir /path/to/raw_planche_videos \
     --output-dir /tmp/planche_staging/images \
     --fps 3.0 \
     --metadata-json /path/to/video_metadata.json
   ```
   Optional `video_metadata.json` format:
   ```json
   {
     "athlete01_tuck_side.mp4": {
       "athlete_id": "athlete_01",
       "video_id": "vid_001",
       "progression": "tuck_planche",
       "camera_view": "side_90deg",
       "lighting": "lowlight"
     }
   }
   ```

2. **Convert exported COCO Keypoints JSON (CVAT / Label Studio / Roboflow) to YOLO-Pose `.txt` labels**:
   ```bash
   .venv/bin/python -m training.prepare_planche_dataset convert-coco \
     --coco-json /path/to/person_keypoints_export.json \
     --output-labels-dir /tmp/planche_staging/labels
   ```

3. **Split strictly by `athlete_id` / `video_id` into `datasets/planche/{images,labels}/{train,val,test}`**:
   ```bash
   .venv/bin/python -m training.prepare_planche_dataset split \
     --images-dir /tmp/planche_staging/images \
     --labels-dir /tmp/planche_staging/labels \
     --dataset-dir datasets/planche \
     --train-ratio 0.70 --val-ratio 0.15 --test-ratio 0.15 \
     --seed 42
   ```

4. **Validate dataset integrity & verify zero cross-split leakage**:
   ```bash
   .venv/bin/python -m training.prepare_planche_dataset validate \
     --data datasets/planche/planche.yaml
   ```

---

## 3. Fine-Tuning Pipeline

`training/train_planche.py` fine-tunes `yolov8n-pose.pt` using transfer learning with default hyperparameters:
- Base weights: `yolov8n-pose.pt` (staged into run directory; original General Model file is verified unchanged via SHA-256 before and after training)
- Image size (`imgsz`): `960`
- Epochs: `100`
- Batch size: `16`
- Optimizer: `AdamW`
- Initial learning rate (`lr0`): `0.001`
- Weight decay: `0.0005`
- Early stopping patience: `20`
- Vertical flip (`flipud`): `0.0` (disabled to preserve support-arm gravity orientation)
- Horizontal flip (`fliplr`): `0.5` (paired with `flip_idx` in `planche.yaml`)

### Commands

```bash
# 1. Pre-flight dry-run check (validates config, GPU/CPU, base weights SHA-256, and dataset readiness)
.venv/bin/python -m training.train_planche --dry-run

# 2. Launch full fine-tuning on GPU (auto-detects CUDA / MPS / CPU, or enforce GPU via --require-gpu)
.venv/bin/python -m training.train_planche \
  --base-weights models/yolov8n-pose.pt \
  --data datasets/planche/planche.yaml \
  --output-weights models/specialized/planche/best.pt \
  --imgsz 960 \
  --epochs 100 \
  --batch 16 \
  --optimizer AdamW \
  --lr0 0.001 \
  --weight-decay 0.0005 \
  --patience 20 \
  --seed 42 \
  --require-gpu
```

Upon completion, `models/specialized/planche/best.pt` and `models/specialized/planche/training_manifest.json` are written automatically.

---

## 4. Comparative Evaluation & Benchmarking

Evaluate the unmodified General `yolov8n-pose.pt` against the fine-tuned Planche `best.pt` on the held-out `datasets/planche/images/test` split:

```bash
.venv/bin/python -m evaluation.evaluate_planche \
  --data datasets/planche/planche.yaml \
  --general-weights models/yolov8n-pose.pt \
  --planche-weights models/specialized/planche/best.pt \
  --output-dir evaluation/results \
  --planche-imgsz 960 \
  --device auto
```

Outputs written to `evaluation/results/`:
- `evaluation_report.json`: Full metrics (`mean_oks`, `map50`, `map75`, `map50_95`, `pck_at_0_1`, `pck_at_0_2`, `normalized_mean_error`, `knee_elbow_confusion`, `ankle_wrist_confusion`, `missing_keypoint_rate`, `missing_wrist_rate`, `missing_ankle_rate`, per-keypoint and 6 focus joint group tables).
- `evaluation_summary.md`: Side-by-side Markdown report table.
- `visualizations/*_comparison.jpg`: 3-panel visual comparisons (`Ground Truth | General YOLOv8-Pose | Planche YOLOv8-Pose`) with uncertain/swapped joints highlighted.

---

## 5. Inference, Routing & Deployment Configuration

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `MODEL_PATH` | `yolov8n-pose.pt` | General YOLOv8n-Pose weights for non-Planche exercises |
| `GENERAL_MODEL_PATH` | `""` (uses `MODEL_PATH`) | Explicit override path for General Pose model |
| `PLANCHE_MODEL_PATH` | `models/specialized/planche/best.pt` | Path to fine-tuned Planche YOLOv8n-Pose weights |
| `PLANCHE_IMGSZ` | `960` | Inference resolution for the specialized Planche model |
| `PLANCHE_FALLBACK_MODE` | `fallback` | `fallback` (controlled fallback to General model with explicit `FALLBACK_TO_GENERAL_MODEL` status) or `strict` (returns explicit `MODEL_UNAVAILABLE` when `best.pt` is missing) |
| `DEVICE` | `cpu` | Inference device (`cpu`, `cuda`, `mps`, `auto`) |

### Running Inference Service

```bash
# Start FastAPI service (controlled fallback active until best.pt is deployed)
PLANCHE_MODEL_PATH=models/specialized/planche/best.pt \
PLANCHE_FALLBACK_MODE=fallback \
DEVICE=auto \
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000

# Inspect model availability & routing decisions
curl -s http://localhost:8000/api/v1/analysis/models | python3 -m json.tool
curl -s http://localhost:8000/health | python3 -m json.tool
```

All existing FastAPI endpoints (`POST /api/v1/analysis/image`, `POST /api/v1/analysis/video`, `POST /api/v1/analysis/video/score`, `POST /api/v1/analysis/live/frame`, `WS /api/v1/analysis/live/ws`) remain 100% backward compatible and automatically route Planche progressions to the specialized Planche model when `best.pt` is present.
