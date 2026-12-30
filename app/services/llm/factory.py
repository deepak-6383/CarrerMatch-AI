"""Build the LLM client for the configured provider (LLM_PROVIDER)."""

from app.core.config import Settings
from app.db.models.document_chunk import EMBEDDING_DIMENSIONS
from app.services.llm.base import LLMClient
from app.services.llm.gemini_client import GeminiClient
from app.services.llm.ollama_client import OllamaClient


def create_llm_client(settings: Settings) -> LLMClient:
    if settings.llm_provider == "gemini":
        assert settings.gemini_api_key is not None  # enforced by Settings validation
        return GeminiClient(
            api_key=settings.gemini_api_key.get_secret_value(),
            model=settings.gemini_model,
            embedding_model=settings.gemini_embedding_model,
            embedding_dimensions=EMBEDDING_DIMENSIONS,
            request_timeout=settings.gemini_request_timeout_seconds,
            connect_timeout=settings.ollama_connect_timeout_seconds,
        )
    return OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        request_timeout=settings.ollama_request_timeout_seconds,
        connect_timeout=settings.ollama_connect_timeout_seconds,
        embedding_model=settings.ollama_embedding_model,
    )
