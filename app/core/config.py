import os
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    PROJECT_NAME: str = "Calisthenics AI Service"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"
    
    # Model Configuration
    MODEL_PATH: str = os.getenv("MODEL_PATH", "yolov8n-pose.pt")
    GENERAL_MODEL_PATH: str = os.getenv("GENERAL_MODEL_PATH", "")
    PLANCHE_MODEL_PATH: str = os.getenv("PLANCHE_MODEL_PATH", "models/specialized/planche/best.pt")
    PLANCHE_IMGSZ: int = int(os.getenv("PLANCHE_IMGSZ", "960"))
    # Routing behavior when Planche weights are unavailable:
    #   "fallback" -> controlled fallback to General model with explicit FALLBACK_TO_GENERAL_MODEL status
    #   "strict"   -> explicit PLANCHE_MODEL_UNAVAILABLE status (no inference fallback)
    PLANCHE_FALLBACK_MODE: str = os.getenv("PLANCHE_FALLBACK_MODE", "fallback")
    CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.25"))
    KEYPOINT_CONF_THRESHOLD: float = float(os.getenv("KEYPOINT_CONF_THRESHOLD", "0.25"))
    DEVICE: str = os.getenv("DEVICE", "cpu")
    
    # Biomechanics & Hold Detection Configuration
    SMOOTHING_ALPHA: float = float(os.getenv("SMOOTHING_ALPHA", "0.65"))
    MIN_HOLD_DURATION_SEC: float = float(os.getenv("MIN_HOLD_DURATION_SEC", "0.5"))
    HOLD_STABILITY_VARIANCE_THRESHOLD: float = float(os.getenv("HOLD_STABILITY_VARIANCE_THRESHOLD", "15.0"))
    
    # Logging Configuration
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    
    # Storage & Outputs
    TEMP_DIR: str = os.getenv("TEMP_DIR", "/tmp/calisthenics_ai")
    MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "100"))
    
    # CORS Configuration
    CORS_ORIGINS: List[str] = ["*"]

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore"
    )


settings = Settings()
