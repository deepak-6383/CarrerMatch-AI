"""Live tests against the real local Ollama. Run with:  python -m pytest -m integration"""

from collections.abc import AsyncIterator

import pytest

from app.core.config import get_settings
from app.services.llm.ollama_client import OllamaClient

pytestmark = pytest.mark.integration


@pytest.fixture
async def ollama() -> AsyncIterator[OllamaClient]:
    settings = get_settings()
    client = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        request_timeout=settings.ollama_request_timeout_seconds,
        connect_timeout=settings.ollama_connect_timeout_seconds,
    )
    yield client
    await client.aclose()


async def test_ollama_is_reachable_and_model_installed(ollama: OllamaClient) -> None:
    health = await ollama.check_health()
    assert health.reachable, "Ollama is not running — start the Ollama app"
    assert health.model_available, f"Run: ollama pull {ollama.model}"


async def test_ollama_generates_text(ollama: OllamaClient) -> None:
    result = await ollama.chat("Reply with exactly one word: ready")
    assert result.content
    assert "<think>" not in result.content
