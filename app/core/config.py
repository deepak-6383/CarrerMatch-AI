"""Application configuration loaded from environment variables and the .env file.

All settings live here so the rest of the code never reads os.environ directly
and secrets are never hardcoded.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings. Values come from env vars, then .env, then defaults."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "CareerMatch AI"
    app_env: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    api_v1_prefix: str = "/api/v1"

    # --- Ollama (local LLM runtime) ---
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:4b"
    # Generation on a local 4B model can take a while; connecting should be fast.
    ollama_request_timeout_seconds: float = Field(default=120.0, gt=0)
    ollama_connect_timeout_seconds: float = Field(default=5.0, gt=0)
    # Context window (tokens) for prompt + answer. Ollama's default is too small for a full resume.
    ollama_num_ctx: int = Field(default=8192, ge=2048)

    # --- Embeddings (semantic similarity, later RAG) ---
    ollama_embedding_model: str = "nomic-embed-text"
    # nomic-embed-text expects these task prefixes; change them together with the model.
    embedding_query_prefix: str = "search_query: "
    embedding_document_prefix: str = "search_document: "

    # --- Database (Neon PostgreSQL) ---
    # SecretStr hides the value in logs/reprs. Optional so the app (and unit tests)
    # can start without a database; DB-backed endpoints report 503 until it is set.
    database_url: SecretStr | None = None
    db_pool_size: int = Field(default=5, ge=1)
    db_max_overflow: int = Field(default=5, ge=0)
    # Neon suspends idle computes; recycle connections before they go stale.
    db_pool_recycle_seconds: int = Field(default=300, gt=0)
    # A suspended Neon compute can take a few seconds to wake up.
    db_connect_timeout_seconds: float = Field(default=10.0, gt=0)
    db_echo_sql: bool = False

    # --- Users ---
    # Version 1 is single-user (multi-user auth is a Version 2 feature in the SOW).
    # All data is owned by this user, so adding real authentication later needs no schema change.
    default_user_email: str = "local-user@careermatch.local"

    # --- Resume processing ---
    resume_max_file_size_mb: int = Field(default=5, ge=1, le=50)
    resume_max_pages: int = Field(default=10, ge=1, le=50)
    # Longer text is truncated before being sent to the LLM (keeps the prompt inside num_ctx).
    resume_llm_max_chars: int = Field(default=12000, ge=1000)

    # --- Job description analysis ---
    job_description_llm_max_chars: int = Field(default=12000, ge=1000)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (read once per process).

    Used as a FastAPI dependency, so tests can override it with
    app.dependency_overrides[get_settings].
    """
    return Settings()
