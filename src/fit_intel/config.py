import os
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _default_cors_origins() -> str:
    return "http://127.0.0.1:8501,http://localhost:8501"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

    app_env: str = "development"
    log_level: str = "INFO"

    hf_home: str = str(PROJECT_ROOT / "models" / "cache" / "huggingface")
    torch_home: str = str(PROJECT_ROOT / "models" / "cache" / "torch")
    mplconfigdir: str = str(PROJECT_ROOT / "models" / "cache" / "matplotlib")

    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_base_url: str = "http://127.0.0.1:8000"

    # Security & privacy (production should set explicit values via env)
    cors_allowed_origins: str = _default_cors_origins()
    feedback_admin_token: str = Field(default="", repr=False, exclude=True)
    rate_limit_enabled: bool = True
    rate_limit_requests: int = 60
    rate_limit_window_seconds: int = 60

    # Optional external LLM provider (deterministic tool router used when unset)
    gemini_api_key: str = Field(default="", repr=False, exclude=True)
    gemini_model: str = "gemini-2.0-flash"
    gemini_timeout_seconds: float = 15.0

    # MongoDB (local default; Atlas uses mongodb+srv:// via env var ONLY)
    mongodb_uri: str = Field(default="mongodb://127.0.0.1:27017", repr=False, exclude=True)
    mongodb_db_name: str = "fit_intelligence"
    mongodb_server_selection_timeout_ms: int = 5000
    mongodb_connect_timeout_ms: int = 5000
    mongodb_socket_timeout_ms: int = 10000
    mongodb_max_pool_size: int = 20
    mongodb_min_pool_size: int = 0
    mongodb_max_idle_time_ms: int = 60000
    mongodb_app_name: str = "cross-brand-fit-intelligence"

    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    enable_sentence_transformers: bool = True

    data_raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    data_processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    size_charts_dir: Path = PROJECT_ROOT / "data" / "size_charts"
    artifacts_dir: Path = PROJECT_ROOT / "models" / "artifacts"
    faiss_dir: Path = PROJECT_ROOT / "models" / "faiss"
    reports_dir: Path = PROJECT_ROOT / "reports"
    figures_dir: Path = PROJECT_ROOT / "reports" / "figures"

    random_seed: int = 42

    def parsed_cors_origins(self) -> list[str]:
        origins = [o.strip() for o in self.cors_allowed_origins.split(",") if o.strip()]
        if self.app_env.lower() == "production":
            # Never permit wildcard CORS in production
            return [o for o in origins if o != "*"]
        return origins


settings = Settings(_env_file=None) if os.getenv("APP_ENV", "").lower() == "production" else Settings()
