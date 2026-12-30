"""API tests for /llm endpoints. The Ollama client is replaced with a fake via dependency override."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_ollama_client
from app.core.config import Settings, get_settings
from app.main import app
from app.services.llm.exceptions import LLMError, LLMTimeoutError
from app.services.llm.ollama_client import ChatResult, OllamaHealth


class FakeOllamaClient:
    provider = "ollama"
    model = "qwen3:4b"
    embedding_model = "nomic-embed-text"

    def __init__(self) -> None:
        self.health = OllamaHealth(
            reachable=True,
            model_available=True,
            available_models=["qwen3:4b", "nomic-embed-text:latest"],
            embedding_model_available=True,
        )
        self.chat_error: LLMError | None = None

    async def check_health(self) -> OllamaHealth:
        return self.health

    async def chat(self, prompt: str, system: str | None = None) -> ChatResult:
        if self.chat_error:
            raise self.chat_error
        return ChatResult(model=self.model, content=f"echo: {prompt}", duration_ms=10, prompt_tokens=1, completion_tokens=2)


@pytest.fixture
def fake_llm(client: TestClient) -> Iterator[FakeOllamaClient]:
    fake = FakeOllamaClient()
    app.dependency_overrides[get_ollama_client] = lambda: fake
    yield fake
    app.dependency_overrides.clear()


def test_llm_health_ok(client: TestClient, fake_llm: FakeOllamaClient) -> None:
    response = client.get("/api/v1/llm/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_llm_health_model_missing_is_degraded(client: TestClient, fake_llm: FakeOllamaClient) -> None:
    fake_llm.health = OllamaHealth(reachable=True, model_available=False, available_models=["llama3:8b"])
    response = client.get("/api/v1/llm/health")
    assert response.status_code == 503
    assert response.json()["status"] == "degraded"


def test_llm_health_embedding_model_missing_is_degraded(client: TestClient, fake_llm: FakeOllamaClient) -> None:
    fake_llm.health = OllamaHealth(reachable=True, model_available=True, embedding_model_available=False)
    response = client.get("/api/v1/llm/health")
    assert response.status_code == 503
    assert response.json()["status"] == "degraded"
    assert response.json()["embedding_model_available"] is False


def test_llm_health_unreachable(client: TestClient, fake_llm: FakeOllamaClient) -> None:
    fake_llm.health = OllamaHealth(reachable=False, model_available=False)
    response = client.get("/api/v1/llm/health")
    assert response.status_code == 503
    assert response.json()["status"] == "unavailable"


def test_generate_returns_model_output(client: TestClient, fake_llm: FakeOllamaClient) -> None:
    response = client.post("/api/v1/llm/generate", json={"prompt": "  hello  "})
    assert response.status_code == 200
    assert response.json()["response"] == "echo: hello"  # whitespace stripped by schema


@pytest.mark.parametrize("body", [{"prompt": ""}, {"prompt": "   "}, {"prompt": "x" * 4001}, {}])
def test_generate_rejects_invalid_input(client: TestClient, fake_llm: FakeOllamaClient, body: dict) -> None:
    assert client.post("/api/v1/llm/generate", json=body).status_code == 422


def test_generate_timeout_returns_504(client: TestClient, fake_llm: FakeOllamaClient) -> None:
    fake_llm.chat_error = LLMTimeoutError("internal detail that must not leak")
    response = client.post("/api/v1/llm/generate", json={"prompt": "hi"})
    assert response.status_code == 504
    assert "internal detail" not in response.text


def test_generate_hidden_in_production(client: TestClient, fake_llm: FakeOllamaClient) -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(app_env="production")
    assert client.post("/api/v1/llm/generate", json={"prompt": "hi"}).status_code == 404
