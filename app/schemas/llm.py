"""Request/response schemas for the LLM endpoints."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class LLMHealthResponse(BaseModel):
    status: Literal["ok", "degraded", "unavailable"]
    provider: str  # "ollama" or "gemini"
    # Name kept for API compatibility: true when the configured provider (Ollama or Gemini) is reachable.
    ollama_reachable: bool
    model: str
    model_available: bool
    embedding_model: str | None
    embedding_model_available: bool
    available_models: list[str]


class GenerateRequest(BaseModel):
    # Strip whitespace first, so a prompt of only spaces fails min_length.
    model_config = ConfigDict(str_strip_whitespace=True)

    prompt: str = Field(min_length=1, max_length=4000, examples=["Explain what a vector database is in two sentences."])
    system: str | None = Field(default=None, max_length=2000)


class GenerateResponse(BaseModel):
    model: str
    response: str
    duration_ms: int | None
    prompt_tokens: int | None
    completion_tokens: int | None
