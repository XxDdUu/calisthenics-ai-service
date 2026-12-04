"""
Dual-Model Router for Calisthenics Pose Estimation.

Routes pose inference between two independent YOLOv8n-Pose models:
1. General Pose Model (`yolov8n-pose.pt` — kept completely unmodified).
2. Specialized Planche Pose Model (`models/specialized/planche/best.pt`).

Routing contract:
- `exercise_type` in Planche family -> Planche Pose Model.
- Any other exercise type -> General Pose Model.
- When Planche weights have not been trained or are unavailable on disk:
  * In `"fallback"` mode (default): returns a controlled fallback to the General model
    with status `FALLBACK_TO_GENERAL_MODEL` and `is_fallback=True` (never silently
    pretending the General model is the specialized Planche model).
  * In `"strict"` mode (`allow_fallback=False`): returns explicit status
    `PLANCHE_MODEL_UNAVAILABLE` with `estimator=None`.
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional

from app.core.config import settings
from app.pose.yolo_pose import YOLOPoseEstimator, _resolve_model_path

logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

PLANCHE_EXERCISE_ALIASES = frozenset(
    {
        "PLANCHE",
        "TUCK_PLANCHE",
        "ADV_TUCK_PLANCHE",
        "ADVANCED_TUCK_PLANCHE",
        "STRADDLE_PLANCHE",
        "FULL_PLANCHE",
        "PLANCHE_LEAN",
        "PLANCHE_PUSHUP",
        "PLANCHE_PUSH_UP",
        "PSEUDO_PLANCHE_PUSHUP",
        "PSEUDO_PLANCHE_PUSH_UP",
    }
)


class ModelRouteStatus(str, Enum):
    GENERAL_ACTIVE = "GENERAL_MODEL_ACTIVE"
    PLANCHE_ACTIVE = "SPECIALIZED_PLANCHE_MODEL_ACTIVE"
    FALLBACK_GENERAL = "FALLBACK_TO_GENERAL_MODEL"
    MODEL_UNAVAILABLE = "PLANCHE_MODEL_UNAVAILABLE"


class SpecializedModelUnavailableError(RuntimeError):
    """Raised when strict Planche routing is requested and Planche weights are unavailable."""


@dataclass(frozen=True)
class ModelRouteDecision:
    exercise_type: str
    requested_model: str
    active_model: Optional[str]
    status: ModelRouteStatus
    is_fallback: bool
    specialized_model_available: bool
    active_weights_path: Optional[str]
    expected_planche_weights_path: str
    message: str
    estimator: Optional[YOLOPoseEstimator]

    def to_metadata_dict(self) -> Dict[str, Any]:
        return {
            "exerciseType": self.exercise_type,
            "requestedModel": self.requested_model,
            "activeModel": self.active_model,
            "status": self.status.value,
            "isFallback": self.is_fallback,
            "specializedModelAvailable": self.specialized_model_available,
            "activeWeightsPath": self.active_weights_path,
            "expectedPlancheWeightsPath": self.expected_planche_weights_path,
            "message": self.message,
        }


def is_planche_exercise(exercise_type: Optional[str]) -> bool:
    """Return True if `exercise_type` belongs to the Planche exercise family."""
    if not exercise_type:
        return False
    normalized = str(exercise_type).strip().upper().replace(" ", "_").replace("-", "_")
    if normalized in PLANCHE_EXERCISE_ALIASES:
        return True
    return "PLANCHE" in normalized


def _resolve_specialized_file(path_str: str) -> str:
    """
    Resolve a specialized model file path WITHOUT falling back to Ultralytics hub download names.
    """
    if os.path.isabs(path_str):
        return path_str
    cwd_abs = os.path.abspath(path_str)
    if os.path.isfile(cwd_abs):
        return cwd_abs
    return os.path.abspath(os.path.join(PROJECT_ROOT, path_str))


class PoseModelRouter:
    """
    Thread-safe router managing independent General and Planche YOLOv8-Pose estimators.
    """

    def __init__(
        self,
        general_model_path: Optional[str] = None,
        planche_model_path: Optional[str] = None,
        device: Optional[str] = None,
        planche_imgsz: Optional[int] = None,
        fallback_mode: Optional[str] = None,
    ):
        configured_general = general_model_path or settings.GENERAL_MODEL_PATH or settings.MODEL_PATH
        self.general_model_path = configured_general
        self.planche_model_path = planche_model_path or settings.PLANCHE_MODEL_PATH
        self.device = device
        self.planche_imgsz = planche_imgsz if planche_imgsz is not None else settings.PLANCHE_IMGSZ
        mode = (fallback_mode or settings.PLANCHE_FALLBACK_MODE or "fallback").strip().lower()
        if mode not in ("fallback", "strict"):
            raise ValueError(f"Unsupported PLANCHE_FALLBACK_MODE '{fallback_mode}'. Expected 'fallback' or 'strict'.")
        self.fallback_mode = mode

        self._lock = threading.Lock()
        self._general_estimator: Optional[YOLOPoseEstimator] = None
        self._planche_estimator: Optional[YOLOPoseEstimator] = None
        self._planche_loaded_mtime: Optional[float] = None
        self._planche_load_error: Optional[str] = None

    @property
    def resolved_general_weights_path(self) -> str:
        return _resolve_model_path(self.general_model_path)

    @property
    def resolved_planche_weights_path(self) -> str:
        return _resolve_specialized_file(self.planche_model_path)

    @property
    def general_estimator(self) -> YOLOPoseEstimator:
        with self._lock:
            if self._general_estimator is None:
                self._general_estimator = YOLOPoseEstimator(
                    model_path=self.general_model_path,
                    device=self.device,
                    imgsz=None,  # Preserve exact default General Model behavior
                )
            return self._general_estimator

    def is_planche_model_available(self) -> bool:
        """Check whether trained Planche weights exist on disk as a distinct file."""
        p_path = self.resolved_planche_weights_path
        if not os.path.isfile(p_path):
            return False
        # Guard against accidentally pointing PLANCHE_MODEL_PATH to the exact same file as GENERAL_MODEL_PATH
        g_path = self.resolved_general_weights_path
        if os.path.isfile(g_path) and os.path.samefile(p_path, g_path):
            logger.warning(
                "[MODEL_ROUTER] PLANCHE_MODEL_PATH ('%s') points to the same file as the General Model; "
                "refusing to treat General weights as specialized Planche weights.",
                p_path,
            )
            return False
        return True

    def _get_or_load_planche_estimator(self) -> Optional[YOLOPoseEstimator]:
        p_path = self.resolved_planche_weights_path
        if not self.is_planche_model_available():
            return None

        with self._lock:
            mtime = os.path.getmtime(p_path)
            if self._planche_estimator is not None and self._planche_loaded_mtime == mtime:
                return self._planche_estimator

            try:
                self._planche_estimator = YOLOPoseEstimator(
                    model_path=p_path,
                    device=self.device,
                    imgsz=self.planche_imgsz,
                )
                self._planche_loaded_mtime = mtime
                self._planche_load_error = None
                logger.info(
                    "[MODEL_ROUTER] Loaded specialized Planche YOLOv8-Pose model from '%s' (imgsz=%s).",
                    p_path,
                    self.planche_imgsz,
                )
                return self._planche_estimator
            except Exception as exc:
                self._planche_estimator = None
                self._planche_loaded_mtime = None
                self._planche_load_error = str(exc)
                logger.error(
                    "[MODEL_ROUTER] Failed to load specialized Planche model from '%s': %s",
                    p_path,
                    exc,
                )
                return None

    def route(
        self,
        exercise_type: Optional[str],
        allow_fallback: Optional[bool] = None,
    ) -> ModelRouteDecision:
        """
        Select the appropriate independent pose estimator for `exercise_type`.

        - Non-Planche exercises -> General Pose Model (`GENERAL_MODEL_ACTIVE`).
        - Planche exercises:
          * Specialized weights available & valid -> Planche Pose Model (`SPECIALIZED_PLANCHE_MODEL_ACTIVE`).
          * Specialized weights unavailable & fallback allowed -> General Pose Model (`FALLBACK_TO_GENERAL_MODEL`).
          * Specialized weights unavailable & strict (`allow_fallback=False`) -> `PLANCHE_MODEL_UNAVAILABLE`.
        """
        ex_label = (exercise_type or "UNKNOWN").strip()
        expected_planche_path = self.resolved_planche_weights_path
        planche_avail = self.is_planche_model_available()

        if not is_planche_exercise(exercise_type):
            gen_est = self.general_estimator
            return ModelRouteDecision(
                exercise_type=ex_label,
                requested_model="general",
                active_model="general",
                status=ModelRouteStatus.GENERAL_ACTIVE,
                is_fallback=False,
                specialized_model_available=planche_avail,
                active_weights_path=gen_est.resolved_model_path,
                expected_planche_weights_path=expected_planche_path,
                message=f"Selected General YOLOv8-Pose model for exercise '{ex_label}'.",
                estimator=gen_est,
            )

        # Exercise is Planche -> try dedicated Planche model first
        planche_est = self._get_or_load_planche_estimator()
        if planche_est is not None:
            return ModelRouteDecision(
                exercise_type=ex_label,
                requested_model="planche",
                active_model="planche",
                status=ModelRouteStatus.PLANCHE_ACTIVE,
                is_fallback=False,
                specialized_model_available=True,
                active_weights_path=planche_est.resolved_model_path,
                expected_planche_weights_path=expected_planche_path,
                message=f"Selected specialized Planche YOLOv8-Pose model ('{planche_est.resolved_model_path}').",
                estimator=planche_est,
            )

        use_fallback = (self.fallback_mode == "fallback") if allow_fallback is None else bool(allow_fallback)
        unavailable_detail = (
            f"load error: {self._planche_load_error}"
            if self._planche_load_error
            else f"weights file not found at '{expected_planche_path}'"
        )

        if use_fallback:
            gen_est = self.general_estimator
            msg = (
                f"Specialized Planche model unavailable ({unavailable_detail}); "
                f"using controlled fallback to General model ('{gen_est.resolved_model_path}')."
            )
            logger.warning("[MODEL_ROUTER] %s", msg)
            return ModelRouteDecision(
                exercise_type=ex_label,
                requested_model="planche",
                active_model="general",
                status=ModelRouteStatus.FALLBACK_GENERAL,
                is_fallback=True,
                specialized_model_available=False,
                active_weights_path=gen_est.resolved_model_path,
                expected_planche_weights_path=expected_planche_path,
                message=msg,
                estimator=gen_est,
            )

        msg = (
            f"Specialized Planche model unavailable ({unavailable_detail}) and fallback is disabled "
            f"(PLANCHE_FALLBACK_MODE='strict'). Train and export weights to '{expected_planche_path}'."
        )
        logger.warning("[MODEL_ROUTER] %s", msg)
        return ModelRouteDecision(
            exercise_type=ex_label,
            requested_model="planche",
            active_model=None,
            status=ModelRouteStatus.MODEL_UNAVAILABLE,
            is_fallback=False,
            specialized_model_available=False,
            active_weights_path=None,
            expected_planche_weights_path=expected_planche_path,
            message=msg,
            estimator=None,
        )

    def get_estimator(self, exercise_type: Optional[str], strict: bool = False) -> YOLOPoseEstimator:
        """Convenience method returning `YOLOPoseEstimator` or raising `SpecializedModelUnavailableError`."""
        decision = self.route(exercise_type, allow_fallback=not strict if strict else None)
        if decision.estimator is None:
            raise SpecializedModelUnavailableError(decision.message)
        return decision.estimator

    def get_models_status(self) -> Dict[str, Any]:
        """Return health & availability metadata for both independent pose models."""
        gen_path = self.resolved_general_weights_path
        planche_path = self.resolved_planche_weights_path
        planche_ready = self.is_planche_model_available()
        return {
            "general": {
                "modelType": "general",
                "configuredPath": self.general_model_path,
                "resolvedPath": gen_path,
                "available": os.path.isfile(gen_path),
            },
            "planche": {
                "modelType": "specialized_planche",
                "configuredPath": self.planche_model_path,
                "resolvedPath": planche_path,
                "available": planche_ready,
                "imgsz": self.planche_imgsz,
                "fallbackMode": self.fallback_mode,
                "status": (
                    ModelRouteStatus.PLANCHE_ACTIVE.value
                    if planche_ready
                    else (
                        ModelRouteStatus.FALLBACK_GENERAL.value
                        if self.fallback_mode == "fallback"
                        else ModelRouteStatus.MODEL_UNAVAILABLE.value
                    )
                ),
            },
        }


_DEFAULT_ROUTER: Optional[PoseModelRouter] = None
_DEFAULT_ROUTER_LOCK = threading.Lock()


def get_default_model_router() -> PoseModelRouter:
    global _DEFAULT_ROUTER
    with _DEFAULT_ROUTER_LOCK:
        if _DEFAULT_ROUTER is None:
            _DEFAULT_ROUTER = PoseModelRouter()
        return _DEFAULT_ROUTER


def reset_default_model_router() -> None:
    global _DEFAULT_ROUTER
    with _DEFAULT_ROUTER_LOCK:
        _DEFAULT_ROUTER = None
