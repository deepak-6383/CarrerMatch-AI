"""Unit tests for GeminiClient and provider selection. Gemini is faked with MockTransport — no network."""

import json
from collections.abc import Callable

import httpx2 as httpx
import pytest
from pydantic import BaseModel, Field

from app.core.config import Settings
from app.services.llm.exceptions import (
    LLMModelNotFoundError,
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from app.services.llm.factory import create_llm_client
from app.services.llm.gemini_client import GeminiClient, gemini_schema, inline_refs
from app.services.llm.ollama_client import OllamaClient

Handler = Callable[[httpx.Request], httpx.Response]
KEY = "test-key-not-real"


def make_client(handler: Handler, dims: int = 3) -> GeminiClient:
    return GeminiClient(
        api_key=KEY,
        model="gemini-test",
        embedding_model="embed-test",
        embedding_dimensions=dims,
        request_timeout=5,
        connect_timeout=1,
        base_url="https://gemini.test/v1beta/",
        max_retries=0,
        transport=httpx.MockTransport(handler),
    )


def answer(text: str, **extra: object) -> dict:
    return {"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}], **extra}


async def test_chat_sends_key_in_header_system_prompt_and_schema() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["key"] = request.headers.get("x-goog-api-key")
        seen["query"] = str(request.url.query)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json=answer(
                '{"a": 1}',
                usageMetadata={"promptTokenCount": 10, "candidatesTokenCount": 3},
                modelVersion="gemini-test-001",
            ),
        )

    client = make_client(handler)
    result = await client.chat("hello", "be brief", json_schema={"type": "object"}, options={"temperature": 0, "num_ctx": 8192})
    await client.aclose()

    assert seen["path"] == "/v1beta/models/gemini-test:generateContent"
    assert seen["key"] == KEY
    assert KEY not in seen["query"]  # the key never goes in the URL
    body = seen["body"]
    assert body["systemInstruction"] == {"parts": [{"text": "be brief"}]}
    assert body["contents"] == [{"role": "user", "parts": [{"text": "hello"}]}]
    assert body["generationConfig"] == {
        "temperature": 0,  # num_ctx is Ollama-only and must not be sent
        "responseMimeType": "application/json",
        "responseJsonSchema": {"type": "object"},
    }
    assert (result.content, result.model, result.prompt_tokens, result.completion_tokens) == ('{"a": 1}', "gemini-test-001", 10, 3)


async def test_chat_skips_thought_parts() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        parts = [{"text": "thinking...", "thought": True}, {"text": "final"}]
        return httpx.Response(200, json={"candidates": [{"content": {"parts": parts}}]})

    client = make_client(handler)
    assert (await client.chat("q")).content == "final"
    await client.aclose()


@pytest.mark.parametrize(
    "payload",
    [
        {"promptFeedback": {"blockReason": "SAFETY"}},
        {"candidates": []},
        {"candidates": [{"content": {"parts": []}, "finishReason": "MAX_TOKENS"}]},
    ],
)
async def test_chat_without_usable_answer_raises(payload: dict) -> None:
    client = make_client(lambda r: httpx.Response(200, json=payload))
    with pytest.raises(LLMResponseError):
        await client.chat("q")
    await client.aclose()


@pytest.mark.parametrize(
    ("status_code", "error"),
    [
        (400, LLMResponseError),
        (401, LLMUnavailableError),
        (403, LLMUnavailableError),
        (404, LLMModelNotFoundError),
        (429, LLMUnavailableError),
        (503, LLMUnavailableError),
    ],
)
async def test_http_errors_map_to_llm_errors(status_code: int, error: type[Exception]) -> None:
    client = make_client(lambda r: httpx.Response(status_code, json={"error": {"message": "x"}}))
    with pytest.raises(error):
        await client.chat("q")
    await client.aclose()


async def test_timeout_and_connection_errors() -> None:
    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    for handler, error in ((timeout, LLMTimeoutError), (down, LLMUnavailableError)):
        client = make_client(handler)
        with pytest.raises(error):
            await client.chat("q")
        await client.aclose()


async def test_rate_limit_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr("app.services.llm.gemini_client.asyncio.sleep", no_sleep)
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(429) if len(calls) == 1 else httpx.Response(200, json=answer("ok"))

    client = GeminiClient(
        api_key=KEY, model="m", embedding_model="e", embedding_dimensions=3, request_timeout=5,
        connect_timeout=1, base_url="https://gemini.test/v1beta/", max_retries=1,
        transport=httpx.MockTransport(handler),
    )
    assert (await client.chat("q")).content == "ok"
    assert len(calls) == 2
    await client.aclose()


async def test_embed_batches_and_requests_dimensions() -> None:
    batches: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1beta/models/embed-test:batchEmbedContents"
        body = json.loads(request.content)
        batches.append(body)
        return httpx.Response(200, json={"embeddings": [{"values": [0.1, 0.2, 0.3]} for _ in body["requests"]]})

    client = make_client(handler)
    vectors = await client.embed([f"t{i}" for i in range(150)])
    await client.aclose()

    assert len(vectors) == 150
    assert [len(b["requests"]) for b in batches] == [100, 50]
    first = batches[0]["requests"][0]
    assert first == {"model": "models/embed-test", "content": {"parts": [{"text": "t0"}]}, "outputDimensionality": 3}
    assert await make_client(handler).embed([]) == []


async def test_embed_rejects_wrong_size_vectors() -> None:
    client = make_client(lambda r: httpx.Response(200, json={"embeddings": [{"values": [0.1]}]}))
    with pytest.raises(LLMResponseError):
        await client.embed(["x"])
    await client.aclose()


async def test_health_reports_models() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        # The chat model is probed by generating; the embedding model by lookup (missing here).
        if request.method == "POST" and request.url.path.endswith("gemini-test:generateContent"):
            return httpx.Response(200, json=answer("p"))
        return httpx.Response(404)

    client = make_client(handler)
    health = await client.check_health()
    assert (health.reachable, health.model_available, health.embedding_model_available) == (True, True, False)
    await client.aclose()

    # Listed but retired for new users: generation returns 404 -> not available.
    retired = make_client(lambda r: httpx.Response(404 if r.method == "POST" else 200, json={}))
    assert (await retired.check_health()).model_available is False
    await retired.aclose()

    bad_key = make_client(lambda r: httpx.Response(403))
    assert (await bad_key.check_health()).reachable is False
    await bad_key.aclose()


def test_inline_refs_resolves_pydantic_defs() -> None:
    class Inner(BaseModel):
        name: str

    class Outer(BaseModel):
        items: list[Inner]
        main: Inner | None = None

    schema = inline_refs(Outer.model_json_schema())
    assert "$defs" not in json.dumps(schema) and "$ref" not in json.dumps(schema)
    assert schema["properties"]["items"]["items"]["properties"]["name"]["type"] == "string"


def test_gemini_schema_drops_constraints_but_keeps_field_names() -> None:
    class Job(BaseModel):
        title: str = Field(max_length=200)
        format: str | None = None  # a field named like a keyword must survive
        skills: list[str] = Field(default_factory=list, max_length=100)
        years: int | None = Field(default=None, ge=0, le=60)

    schema = gemini_schema(Job.model_json_schema())
    props = schema["properties"]
    assert set(props) == {"title", "format", "skills", "years"}
    text = json.dumps(schema)
    for keyword in ("maxLength", "maxItems", "minimum", "maximum", '"default"'):
        assert keyword not in text
    assert schema["required"] == ["title"]


def test_factory_selects_provider() -> None:
    assert isinstance(create_llm_client(Settings(_env_file=None)), OllamaClient)
    gemini = create_llm_client(Settings(_env_file=None, llm_provider="gemini", gemini_api_key=KEY))
    assert isinstance(gemini, GeminiClient) and gemini.provider == "gemini"


def test_gemini_provider_requires_key() -> None:
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        Settings(_env_file=None, llm_provider="gemini")
