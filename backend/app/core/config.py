"""Centralized settings management via Pydantic Settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "PharmaIntelligence"
    app_env: Literal["development", "testing", "staging", "production"] = "development"
    debug: bool = True
    api_v1_prefix: str = "/api/v1"

    # Security & JWT
    secret_key: str = Field(
        default="dev-only-insecure-secret-key-replace-in-production-64bytes-minimum"
    )
    access_token_expire_minutes: int = 60
    refresh_token_expire_days: int = 7
    algorithm: str = "HS256"

    # Database
    database_url: str = "sqlite:///./data/pharmaintelligence.db"
    sql_echo: bool = False

    # Redis & Celery
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"
    use_celery: bool = False

    # Neo4j Knowledge Graph
    neo4j_enabled: bool = False
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "neo4j_secret"

    # MLflow
    mlflow_tracking_uri: str = "file:./mlruns"
    mlflow_experiment_name: str = "biofusion_moe"

    # Storage paths
    artifacts_dir: Path = Path("./artifacts")
    datasets_dir: Path = Path("./data/datasets")
    models_dir: Path = Path("./artifacts/models")

    # Hardware & Execution Device
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    cpu_threads: int = 0
    inference_batch_size: int = 0
    use_amp: bool = False
    max_batch_predict_size: int = 128
    max_smiles_length: int = 1024

    # Foundation Model Settings
    hf_model_name: str = "seyonec/ChemBERTa-zinc-base-v1"
    hf_offline_mode: bool = False

    # Optional LLM provider for LangGraph synthesis
    llm_provider: Literal["none", "openai", "anthropic", "gemini"] = "none"
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    google_api_key: str | None = None

    # CORS
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def ensure_directories(self) -> None:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.datasets_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        if self.database_url.startswith("sqlite:///"):
            db_path = Path(self.database_url.replace("sqlite:///", ""))
            db_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
