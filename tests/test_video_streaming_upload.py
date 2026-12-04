import os
import tempfile
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app
from app.services.video_pipeline import (
    validate_video_file,
    video_scoring_pipeline,
)


client = TestClient(app)


def test_settings_default_upload_limit_matches_backend_100mb():
    assert settings.MAX_UPLOAD_SIZE_MB == 100


def test_validate_video_file_checks_header_and_size_without_loading_payload():
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        # Valid ISO BMFF / MP4 ftyp header followed by sparse padding
        tmp.write(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 64)
        tmp_path = tmp.name

    try:
        ok, err = validate_video_file(tmp_path, max_size_mb=1)
        assert ok is True
        assert err == ""

        # Extend sparsely beyond 1 MB without buffering in RAM
        with open(tmp_path, "ab") as f:
            f.truncate(2 * 1024 * 1024)

        ok_large, err_large = validate_video_file(tmp_path, max_size_mb=1)
        assert ok_large is False
        assert "exceeds maximum allowed size of 1 MB" in err_large
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_score_video_streams_to_temp_file_and_cleans_up_on_error():
    recorded_calls = []

    def fake_process_video(**kwargs):
        recorded_calls.append(kwargs)
        video_path = kwargs.get("video_path")
        assert video_path and os.path.exists(video_path)
        assert kwargs.get("video_bytes") is None
        raise RuntimeError("Simulated inference error")

    payload = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 2048
    with patch.object(video_scoring_pipeline, "process_video", side_effect=fake_process_video):
        resp = client.post(
            "/api/v1/analysis/video/score?exercise=PUSH_UP",
            files={"file": ("clip.mp4", payload, "video/mp4")},
        )

    assert resp.status_code == 500
    assert len(recorded_calls) == 1
    staged_path = recorded_calls[0]["video_path"]
    assert not os.path.exists(staged_path), "Staged upload temp file must be removed even on error"


def test_score_video_rejects_oversized_stream_with_413_and_cleans_temp_file(tmp_path):
    oversized_payload = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * (2 * 1024 * 1024)
    before = set(os.listdir(video_scoring_pipeline.temp_dir)) if os.path.exists(video_scoring_pipeline.temp_dir) else set()

    with patch("app.api.routes.analysis.settings.MAX_UPLOAD_SIZE_MB", 1):
        resp = client.post(
            "/api/v1/analysis/video/score?exercise=SQUAT",
            files={"file": ("huge.mp4", oversized_payload, "video/mp4")},
        )

    assert resp.status_code == 413
    after = set(os.listdir(video_scoring_pipeline.temp_dir)) if os.path.exists(video_scoring_pipeline.temp_dir) else set()
    new_upload_files = [f for f in (after - before) if f.startswith("upload_")]
    assert new_upload_files == []
