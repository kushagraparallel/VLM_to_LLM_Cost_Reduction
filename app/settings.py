"""Application settings loaded from environment variables."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime configuration; secrets are supplied through environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "VLM-to-LLM Cost Reduction"
    app_env: str = "development"
    log_level: str = "INFO"
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    llm_provider: str = "gemini"
    vlm_provider: str = "gemini"
    gemini_api_key: str | None = None
    gemini_use_vertexai: bool = False
    google_cloud_project: str | None = None
    google_cloud_location: str = "global"
    gemini_llm_model: str = "gemini-3.8-flash"
    gemini_vlm_model: str = "gemini-3.8-flash"
    groq_api_key: str | None = None
    groq_llm_model: str | None = None
    groq_vlm_model: str | None = None
    aws_region: str = "us-east-1"
    aws_access_key_id: str | None = None
    aws_secret_access_key: str | None = None
    aws_session_token: str | None = None
    bedrock_llm_model_id: str | None = None
    bedrock_vlm_model_id: str | None = None

    yolo_model_path: str = "models/yolo26n_openvino_model"
    yolo_weights_path: str = "models/yolo26n.pt"
    yolo_confidence: float = Field(default=0.25, ge=0.0, le=1.0)
    yolo_image_size: int = Field(default=640, gt=0)
    yolo_device: str = "intel:cpu"
    paddleocr_language: str = "en"
    # Optional explicit PaddleOCR model overrides. Left unset (the default),
    # a known-fast detector/recognizer pairing is used for
    # PADDLEOCR_LANGUAGE=en (see paddle_ocr.py), and paddleocr's own
    # per-language default is used for any other language.
    paddleocr_detection_model_name: str | None = None
    paddleocr_recognition_model_name: str | None = None
    # PaddleOCR's predict() call holds Python's GIL for its whole duration
    # (confirmed empirically), so it runs in a separate process rather than
    # a thread. Each worker duplicates the OCR model in memory, so keep this
    # small; 1 is enough for a single-user/low-concurrency deployment.
    ocr_process_pool_workers: int = Field(default=1, ge=1)
    preload_models_on_startup: bool = True
    structured_evidence_max_tokens: int = Field(default=6000, gt=0)
    max_upload_size_mb: int = Field(default=15, gt=0)
    results_db_path: str = "data/results.sqlite3"
    pricing_config_path: str = "config/model_pricing.json"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return one cached settings instance per process."""
    return Settings()
