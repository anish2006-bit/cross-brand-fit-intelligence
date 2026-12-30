from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    log_level: str = "INFO"

    hf_home: str = str(PROJECT_ROOT / "models" / "cache" / "huggingface")
    torch_home: str = str(PROJECT_ROOT / "models" / "cache" / "torch")
    mplconfigdir: str = str(PROJECT_ROOT / "models" / "cache" / "matplotlib")

    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_base_url: str = "http://127.0.0.1:8000"

    mongodb_uri: str = "mongodb://127.0.0.1:27017"
    mongodb_db_name: str = "fit_intelligence"
    mongodb_server_selection_timeout_ms: int = 2000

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


settings = Settings()
