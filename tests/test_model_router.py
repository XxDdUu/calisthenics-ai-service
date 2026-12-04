"""Unit and API tests for independent General vs Planche model routing."""

from __future__ import annotations

import shutil
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.pose.model_router import (
    ModelRouteStatus,
    PoseModelRouter,
    SpecializedModelUnavailableError,
    is_planche_exercise,
)
from app.pose.yolo_pose import clear_model_cache
from app.services.analyzer import CalisthenicsAnalyzerService
from app.services.video_pipeline import VideoScoringPipeline


@pytest.mark.parametrize(
    "exercise,expected",
    [
        ("planche", True),
        ("PLANCHE", True),
        ("full_planche", True),
        ("STRADDLE_PLANCHE", True),
        ("adv_tuck_planche", True),
        ("Advanced Tuck Planche", True),
        ("Tuck Planche", True),
        ("planche_lean", True),
        ("planche_pushup", True),
        ("planche_push_up", True),
        ("squat", False),
        ("PUSH_UP", False),
        ("PIKE_PUSH_UP", False),
        ("PULL_UP", False),
        ("FRONT_LEVER", False),
        ("HANDSTAND", False),
        ("DIPS", False),
        ("MUSCLE_UP", False),
        ("L_SIT", False),
        ("", False),
        (None, False),
    ],
)
def test_is_planche_exercise_matching(exercise, expected):
    assert is_planche_exercise(exercise) is expected


def test_router_non_planche_always_uses_general_model(tmp_path: Path):
    missing_planche = tmp_path / "nonexistent_planche_best.pt"
    router = PoseModelRouter(
        general_model_path="models/yolov8n-pose.pt",
        planche_model_path=str(missing_planche),
        device="cpu",
        fallback_mode="strict",
    )

    decision = router.route("SQUAT")
    assert decision.status == ModelRouteStatus.GENERAL_ACTIVE
    assert decision.requested_model == "general"
    assert decision.active_model == "general"
    assert decision.is_fallback is False
    assert decision.estimator is router.general_estimator


def test_router_controlled_fallback_does_not_pretend_general_is_planche(tmp_path: Path):
    missing_planche = tmp_path / "missing_best.pt"
    router = PoseModelRouter(
        general_model_path="models/yolov8n-pose.pt",
        planche_model_path=str(missing_planche),
        device="cpu",
        fallback_mode="fallback",
    )

    decision = router.route("FULL_PLANCHE")
    assert decision.status == ModelRouteStatus.FALLBACK_GENERAL
    assert decision.requested_model == "planche"
    assert decision.active_model == "general"
    assert decision.is_fallback is True
    assert decision.specialized_model_available is False
    assert decision.estimator is router.general_estimator


def test_router_strict_mode_returns_explicit_unavailable(tmp_path: Path):
    missing_planche = tmp_path / "missing_best.pt"
    router = PoseModelRouter(
        general_model_path="models/yolov8n-pose.pt",
        planche_model_path=str(missing_planche),
        device="cpu",
        fallback_mode="strict",
    )

    decision = router.route("TUCK_PLANCHE")
    assert decision.status == ModelRouteStatus.MODEL_UNAVAILABLE
    assert decision.requested_model == "planche"
    assert decision.active_model is None
    assert decision.is_fallback is False
    assert decision.specialized_model_available is False
    assert decision.estimator is None

    with pytest.raises(SpecializedModelUnavailableError):
        router.get_estimator("PLANCHE", strict=True)


def test_router_rejects_samefile_general_weights_disguised_as_planche():
    """Never silently accept the exact same General weights path as specialized Planche weights."""
    router = PoseModelRouter(
        general_model_path="models/yolov8n-pose.pt",
        planche_model_path="models/yolov8n-pose.pt",
        device="cpu",
        fallback_mode="strict",
    )
    assert router.is_planche_model_available() is False
    decision = router.route("PLANCHE")
    assert decision.status == ModelRouteStatus.MODEL_UNAVAILABLE


def test_router_loads_independent_planche_weights_when_present(tmp_path: Path):
    """When a distinct specialized .pt file exists, router loads it independently with imgsz=960."""
    src_general = Path("models/yolov8n-pose.pt").resolve()
    specialized_copy = tmp_path / "specialized_planche_best.pt"
    shutil.copy2(str(src_general), str(specialized_copy))

    clear_model_cache()
    router = PoseModelRouter(
        general_model_path=str(src_general),
        planche_model_path=str(specialized_copy),
        device="cpu",
        planche_imgsz=960,
        fallback_mode="strict",
    )

    planche_dec = router.route("STRADDLE_PLANCHE")
    general_dec = router.route("PULL_UP")

    assert planche_dec.status == ModelRouteStatus.PLANCHE_ACTIVE
    assert planche_dec.active_model == "planche"
    assert planche_dec.is_fallback is False
    assert planche_dec.specialized_model_available is True
    assert planche_dec.estimator is not None
    assert planche_dec.estimator.imgsz == 960

    assert general_dec.status == ModelRouteStatus.GENERAL_ACTIVE
    assert general_dec.estimator is not None
    assert general_dec.estimator.imgsz is None
    assert planche_dec.estimator is not general_dec.estimator


def test_strict_mode_services_and_health_endpoints(tmp_path: Path):
    missing_planche = tmp_path / "untrained_best.pt"
    strict_router = PoseModelRouter(
        general_model_path="models/yolov8n-pose.pt",
        planche_model_path=str(missing_planche),
        device="cpu",
        fallback_mode="strict",
    )

    # 1. Image analyzer returns controlled unavailable response in strict mode
    svc = CalisthenicsAnalyzerService(model_router=strict_router)
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    _, jpg = cv2.imencode(".jpg", img)
    img_res = svc.analyze_image(jpg.tobytes(), target_progression="FULL_PLANCHE", side_view=True)
    assert img_res.success is False
    assert "unavailable" in img_res.message.lower()

    # 2. Video scoring pipeline returns MODEL_UNAVAILABLE for Planche in strict mode
    sample_vid = Path("benchmark_data/videos/planche_real_video.mp4")
    vid_pipeline = VideoScoringPipeline(model_router=strict_router)
    vid_res = vid_pipeline.process_video(
        video_bytes=sample_vid.read_bytes(),
        exercise_name="PLANCHE",
        sample_fps=5,
        side_view=True,
    )
    assert vid_res.status == "MODEL_UNAVAILABLE"
    assert vid_res.score is None
    assert vid_res.metrics["modelRouting"]["status"] == "PLANCHE_MODEL_UNAVAILABLE"

    # 3. Health & /api/v1/analysis/models endpoints expose routing metadata cleanly
    client = TestClient(app)
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    h_json = health_resp.json()
    assert h_json["status"] == "healthy"
    assert "models" in h_json
    assert h_json["models"]["general"]["available"] is True

    models_resp = client.get("/api/v1/analysis/models")
    assert models_resp.status_code == 200
    m_json = models_resp.json()
    assert "models" in m_json
    assert "routing" in m_json
    assert m_json["routing"]["other_exercises"]["status"] == "GENERAL_MODEL_ACTIVE"
