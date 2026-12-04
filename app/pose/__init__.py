"""Pose estimation, tracking, and exercise-aware model routing."""

from app.pose.model_router import (
    ModelRouteDecision,
    ModelRouteStatus,
    PoseModelRouter,
    SpecializedModelUnavailableError,
    get_default_model_router,
    is_planche_exercise,
    reset_default_model_router,
)
from app.pose.yolo_pose import COCO_KEYPOINTS, YOLOPoseEstimator, clear_model_cache

__all__ = [
    "COCO_KEYPOINTS",
    "ModelRouteDecision",
    "ModelRouteStatus",
    "PoseModelRouter",
    "SpecializedModelUnavailableError",
    "YOLOPoseEstimator",
    "clear_model_cache",
    "get_default_model_router",
    "is_planche_exercise",
    "reset_default_model_router",
]
