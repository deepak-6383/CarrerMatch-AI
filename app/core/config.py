"""Application configuration loaded from environment variables and the .env file.

All settings live here so the rest of the code never reads os.environ directly
and secrets are never hardcoded.
"""

from functools import lru_cache
import json
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

MCP_TOKEN_MIN_LENGTH = 32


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
    # Browser origins allowed to call the API directly, e.g. https://careermatch.vercel.app
    # Accepts a JSON list, a comma-separated list or a single URL. Empty = CORS off (same-origin only).
    cors_allowed_origins: Annotated[list[str], NoDecode] = []

    # --- LLM provider ---
    # "ollama" = local models (development). "gemini" = Google Gemini API (hosting without a GPU/RAM for Ollama).
    llm_provider: Literal["ollama", "gemini"] = "ollama"

    # --- Gemini (used when LLM_PROVIDER=gemini) ---
    # Free key: https://aistudio.google.com/apikey. Never commit it; set it as an environment variable.
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"
    gemini_request_timeout_seconds: float = Field(default=120.0, gt=0)

    # --- Ollama (local LLM runtime) ---
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:4b"
    # Generation on a local 4B model can take a while; connecting should be fast.
    ollama_request_timeout_seconds: float = Field(default=120.0, gt=0)
    ollama_connect_timeout_seconds: float = Field(default=5.0, gt=0)
    # Context window (tokens) for prompt + answer. Ollama's default is too small for a full resume.
    ollama_num_ctx: int = Field(default=8192, ge=2048)

    # --- Embeddings (semantic similarity in matching, RAG) ---
    ollama_embedding_model: str = "nomic-embed-text"
    # nomic-embed-text expects these task prefixes; change them together with the model.
    embedding_query_prefix: str = "search_query: "
    embedding_document_prefix: str = "search_document: "

    # --- RAG career assistant ---
    # Chunk size in characters: big enough for one resume role / one JD section,
    # small enough that a retrieved chunk is about a single topic.
    rag_chunk_size: int = Field(default=800, ge=200, le=4000)
    rag_chunk_overlap: int = Field(default=100, ge=0, le=1000)
    rag_top_k: int = Field(default=6, ge=1, le=20)
    # Cheap filter: if no chunk is at least this similar to the question, it is clearly unrelated
    # and is answered without calling the LLM. Deliberately low (calibrated on nomic-embed-text):
    # borderline questions go to the LLM, which decides. Re-calibrate if the embedding model changes.
    rag_min_similarity: float = Field(default=0.48, ge=0.0, le=1.0)

    # --- Matching similarity thresholds (calibrated on nomic-embed-text) ---
    # Each embedding model scores similarity on its own scale: re-calibrate when changing models.
    match_evidence_supported: float = Field(default=0.72, ge=0.0, le=1.0)
    match_evidence_partial: float = Field(default=0.65, ge=0.0, le=1.0)
    match_skill_similarity: float = Field(default=0.78, ge=0.0, le=1.0)

    # --- AI career agent (LangGraph) ---
    # Earlier messages of the conversation given to the planner, so "that job" can be understood.
    agent_history_messages: int = Field(default=6, ge=0, le=20)
    # Upper bound on jobs scored in one "which job suits me best" request (each is a match computation).
    agent_max_jobs_to_rank: int = Field(default=10, ge=1, le=50)
    # A requested consequential action (e.g. a deletion) must be confirmed within this time.
    agent_confirmation_ttl_minutes: int = Field(default=15, ge=1, le=1440)

    # --- MCP server (job management tools for external AI clients) ---
    # Bearer tokens for the /mcp endpoint. MCP is disabled until MCP_API_TOKEN is set.
    # Full token: read + write tools. Read-only token (optional): read tools only.
    # Generate with:  python -c "import secrets; print(secrets.token_urlsafe(32))"
    mcp_api_token: SecretStr | None = None
    mcp_readonly_token: SecretStr | None = None
    # Public base URL of this API, used as the token issuer identity in MCP auth metadata.
    mcp_public_url: str = "http://127.0.0.1:8000"
    # DNS-rebinding protection: Host / Origin headers accepted by /mcp ("*" = any port).
    mcp_allowed_hosts: list[str] = ["127.0.0.1:*", "localhost:*", "[::1]:*"]
    mcp_allowed_origins: list[str] = ["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"]

    @field_validator("mcp_api_token", "mcp_readonly_token", mode="before")
    @classmethod
    def _blank_token_means_unset(cls, value: object) -> object:
        # "MCP_API_TOKEN=" (as in .env.example) means "not configured", not an empty password.
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("mcp_api_token", "mcp_readonly_token")
    @classmethod
    def _strong_token(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None and len(value.get_secret_value()) < MCP_TOKEN_MIN_LENGTH:
            raise ValueError(f"MCP tokens must be at least {MCP_TOKEN_MIN_LENGTH} characters (use secrets.token_urlsafe(32))")
        return value

    @field_validator("cors_allowed_origins", mode="before")
    @classmethod
    def _parse_origins(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        text = value.strip()
        if text.startswith("["):
            return json.loads(text)
        # Browsers send origins without a trailing slash, so strip it to avoid silent mismatches.
        return [item.strip().rstrip("/") for item in text.split(",") if item.strip()]

    @field_validator("gemini_api_key", mode="before")
    @classmethod
    def _blank_key_means_unset(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value

    @model_validator(mode="after")
    def _gemini_needs_key(self) -> "Settings":
        if self.llm_provider == "gemini" and self.gemini_api_key is None:
            raise ValueError("LLM_PROVIDER=gemini requires GEMINI_API_KEY")
        if self.match_evidence_partial > self.match_evidence_supported:
            raise ValueError("MATCH_EVIDENCE_PARTIAL must not exceed MATCH_EVIDENCE_SUPPORTED")
        return self

    @model_validator(mode="after")
    def _distinct_tokens(self) -> "Settings":
        full, readonly = self.mcp_api_token, self.mcp_readonly_token
        if full and readonly and full.get_secret_value() == readonly.get_secret_value():
            raise ValueError("MCP_READONLY_TOKEN must differ from MCP_API_TOKEN")
        return self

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
