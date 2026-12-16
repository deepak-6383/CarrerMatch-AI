"""Unit tests for OllamaClient. Ollama is faked with httpx2.MockTransport — no network."""

import json
from collections.abc import Callable

import httpx2 as httpx
import pytest

from app.services.llm.exceptions import (
    LLMModelNotFoundError,
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from app.services.llm.ollama_client import OllamaClient

Handler = Callable[[httpx.Request], httpx.Response]


def make_client(handler: Handler, model: str = "qwen3:4b") -> OllamaClient:
    return OllamaClient(
        base_url="http://ollama.test",
        model=model,
        request_timeout=5,
        connect_timeout=1,
        transport=httpx.MockTransport(handler),
    )


async def test_list_models_returns_names() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [{"name": "qwen3:4b"}, {"name": "nomic-embed-text:latest"}]})

    client = make_client(handler)
    assert await client.list_models() == ["qwen3:4b", "nomic-embed-text:latest"]
    await client.aclose()


@pytest.mark.parametrize(
    ("configured", "installed", "expected"),
    [
        ("qwen3:4b", ["qwen3:4b"], True),
        ("qwen3:4b", ["llama3:8b"], False),
        ("qwen3", ["qwen3:latest"], True),  # missing tag means ':latest'
    ],
)
async def test_check_health_model_availability(configured: str, installed: list[str], expected: bool) -> None:
    client = make_client(lambda _: httpx.Response(200, json={"models": [{"name": n} for n in installed]}), configured)
    health = await client.check_health()
    assert health.reachable is True
    assert health.model_available is expected
    await client.aclose()


async def test_embed_returns_vectors_in_order() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        assert request.url.path == "/api/embed"
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2], [0.3, 0.4]]})

    client = OllamaClient(
        "http://ollama.test", "qwen3:4b", 5, 1, httpx.MockTransport(handler), embedding_model="nomic-embed-text"
    )
    vectors = await client.embed(["a", "b"])
    await client.aclose()

    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert captured == {"model": "nomic-embed-text", "input": ["a", "b"], "truncate": True}


async def test_embed_rejects_wrong_vector_count() -> None:
    client = OllamaClient(
        "http://ollama.test",
        "qwen3:4b",
        5,
        1,
        httpx.MockTransport(lambda _: httpx.Response(200, json={"embeddings": [[0.1]]})),
        embedding_model="nomic-embed-text",
    )
    with pytest.raises(LLMResponseError):
        await client.embed(["a", "b"])
    await client.aclose()


async def test_embed_without_model_raises() -> None:
    with pytest.raises(LLMModelNotFoundError):
        await make_client(lambda _: httpx.Response(200)).embed(["a"])


async def test_check_health_reports_embedding_model() -> None:
    models = {"models": [{"name": "qwen3:4b"}, {"name": "nomic-embed-text:latest"}]}
    client = OllamaClient(
        "http://ollama.test", "qwen3:4b", 5, 1,
        httpx.MockTransport(lambda _: httpx.Response(200, json=models)),
        embedding_model="nomic-embed-text",
    )
    health = await client.check_health()
    await client.aclose()
    assert health.embedding_model_available is True


async def test_check_health_unreachable_does_not_raise() -> None:
    client = make_client(_refuse_connection)
    health = await client.check_health()
    assert health.reachable is False
    assert health.model_available is False
    await client.aclose()


async def test_chat_sends_expected_payload_and_parses_result() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "model": "qwen3:4b",
                "message": {"role": "assistant", "content": "  Hello!  "},
                "total_duration": 2_500_000_000,
                "prompt_eval_count": 12,
                "eval_count": 3,
            },
        )

    client = make_client(handler)
    result = await client.chat("Say hello", system="Be brief")
    await client.aclose()

    assert captured["model"] == "qwen3:4b"
    assert captured["stream"] is False
    assert captured["think"] is False
    assert captured["messages"] == [
        {"role": "system", "content": "Be brief"},
        {"role": "user", "content": "Say hello"},
    ]
    assert result.content == "Hello!"
    assert result.duration_ms == 2500
    assert result.prompt_tokens == 12
    assert result.completion_tokens == 3
    assert "format" not in captured
    assert "options" not in captured


async def test_chat_forwards_json_schema_and_options() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": '{"ok": true}'}})

    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    client = make_client(handler)
    await client.chat("x", json_schema=schema, options={"temperature": 0, "num_ctx": 8192})
    await client.aclose()

    assert captured["format"] == schema
    assert captured["options"] == {"temperature": 0, "num_ctx": 8192}


def _refuse_connection(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


def _time_out(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("read timed out", request=request)


@pytest.mark.parametrize(
    ("handler", "expected_error"),
    [
        (_refuse_connection, LLMUnavailableError),
        (_time_out, LLMTimeoutError),
        (lambda r: httpx.Response(404, json={"error": "model 'qwen3:4b' not found"}), LLMModelNotFoundError),
        (lambda r: httpx.Response(500, json={"error": "out of memory"}), LLMResponseError),
        (lambda r: httpx.Response(200, text="not json"), LLMResponseError),
        (lambda r: httpx.Response(200, json={"message": {}}), LLMResponseError),
    ],
    ids=["unreachable", "timeout", "model-missing", "server-error", "invalid-json", "no-content"],
)
async def test_chat_failures_map_to_domain_errors(handler: Handler, expected_error: type[Exception]) -> None:
    client = make_client(handler)
    with pytest.raises(expected_error):
        await client.chat("hi")
    await client.aclose()
