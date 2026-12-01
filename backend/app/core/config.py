"""Application configuration powered by pydantic-settings."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _resolve_repo_root() -> Path:
    """Resolve repository root consistently across local dev and Docker (/app)."""
    current = Path(__file__).resolve()
    # backend/app/core/config.py -> parents[3] == repo root
    for candidate in (current.parents[3], current.parents[2]):
        if (candidate / "frontend").is_dir() or (candidate / "pyproject.toml").is_file():
            return candidate
    return current.parents[3]


REPO_ROOT = _resolve_repo_root()


class Settings(BaseSettings):
    """Strongly typed application settings loaded from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ── App ────────────────────────────────────────────────
    app_name: str = "Diting Agentic RAG API"
    env: Literal["dev", "test", "prod"] = "dev"
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:8000",
            "http://127.0.0.1:8000",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]
    )

    # ── Auth & Security ────────────────────────────────────
    jwt_secret_key: str = Field(..., min_length=16)
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 1440
    admin_invite_code: str = ""
    password_pbkdf2_rounds: int = 310000

    # ── Infrastructure ─────────────────────────────────────
    database_url: str = "postgresql+psycopg2://postgres:postgres@localhost:5432/langchain_app"
    redis_url: str = "redis://localhost:6379/0"
    redis_key_prefix: str = "diting"
    redis_cache_ttl_seconds: int = 300
    milvus_host: str = "localhost"
    milvus_port: int = 19530

    # ── LLM & RAG ──────────────────────────────────────────
    ark_api_key: str = ""
    model: str = ""
    base_url: str = ""
    grade_model: str = ""

    embedding_model: str = "BAAI/bge-m3"
    embedding_device: str = "cpu"
    dense_embedding_dim: int = 1024

    rerank_model: str = ""
    rerank_binding_host: str = ""
    rerank_api_key: str = ""

    auto_merge_enabled: bool = True
    auto_merge_threshold: int = 2
    leaf_retrieve_level: int = 3

    # ── External Tools & MCP ───────────────────────────────
    amap_weather_api: str = ""
    amap_api_key: str = ""
    mcp_servers_json: str = ""

    # ── Paths (keep all data & HF models inside project dir, never C: drive) ─
    repo_root: Path = Field(default=REPO_ROOT)
    data_dir: Path | None = None
    models_dir: Path | None = None
    hf_home: Path | None = None
    frontend_dir: Path | None = None

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return []
            if stripped.startswith("["):
                import json

                return json.loads(stripped)
            return [item.strip() for item in stripped.split(",") if item.strip()]
        return value

    @property
    def resolved_data_dir(self) -> Path:
        return (self.data_dir or (self.repo_root / "data")).resolve()

    @property
    def resolved_upload_dir(self) -> Path:
        return self.resolved_data_dir / "documents"

    @property
    def resolved_models_dir(self) -> Path:
        return (self.models_dir or (self.repo_root / "models")).resolve()

    @property
    def resolved_hf_home(self) -> Path:
        return (self.hf_home or (self.resolved_models_dir / "huggingface")).resolve()

    @property
    def resolved_frontend_dir(self) -> Path:
        return (self.frontend_dir or (self.repo_root / "frontend")).resolve()

    @property
    def resolved_grade_model(self) -> str:
        return self.grade_model or self.model

    def configure_model_cache_env(self) -> Path:
        """Force HuggingFace / sentence-transformers caches into the project directory."""
        hf_dir = self.resolved_hf_home
        hf_dir.mkdir(parents=True, exist_ok=True)
        hub_dir = hf_dir / "hub"
        hub_dir.mkdir(parents=True, exist_ok=True)

        os.environ["HF_HOME"] = str(hf_dir)
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub_dir)
        os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(hf_dir)
        return hf_dir


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
