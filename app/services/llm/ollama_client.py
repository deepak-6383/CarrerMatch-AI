"""Async client for the Ollama REST API.

One instance is created at application startup and shared by all requests,
so HTTP connections to Ollama are pooled and reused.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import httpx2 as httpx

from app.services.llm.exceptions import (
    LLMModelNotFoundError,
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OllamaHealth:
    reachable: bool
    model_available: bool
    available_models: list[str] = field(default_factory=list)
    embedding_model_available: bool = False


@dataclass(frozen=True)
class ChatResult:
    model: str
    content: str
    duration_ms: int | None
    prompt_tokens: int | None
    completion_tokens: int | None


def _normalize_model_name(name: str) -> str:
    """Ollama treats 'qwen3' and 'qwen3:latest' as the same model."""
    return name if ":" in name else f"{name}:latest"


class OllamaClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        request_timeout: float,
        connect_timeout: float,
        transport: httpx.AsyncBaseTransport | None = None,
        *,
        embedding_model: str | None = None,
    ) -> None:
        self._model = model
        self._embedding_model = embedding_model
        # `transport` is only passed in tests, to fake Ollama without a network.
        self._client = httpx.AsyncClient(
            base_url=base_url,
            timeout=httpx.Timeout(request_timeout, connect=connect_timeout),
            transport=transport,
        )

    @property
    def provider(self) -> str:
        return "ollama"

    @property
    def model(self) -> str:
        return self._model

    @property
    def embedding_model(self) -> str | None:
        return self._embedding_model

    async def aclose(self) -> None:
        await self._client.aclose()

    async def list_models(self) -> list[str]:
        """Return the names of all models pulled into Ollama."""
        data = await self._request("GET", "/api/tags")
        models = data.get("models", [])
        return [m["name"] for m in models if isinstance(m, dict) and "name" in m]

    async def check_health(self) -> OllamaHealth:
        """Report reachability and model availability. Never raises."""
        try:
            models = await self.list_models()
        except (LLMUnavailableError, LLMTimeoutError, LLMResponseError) as exc:
            logger.warning("Ollama health check failed: %s", exc)
            return OllamaHealth(reachable=False, model_available=False)

        installed = {_normalize_model_name(m) for m in models}
        return OllamaHealth(
            reachable=True,
            model_available=_normalize_model_name(self._model) in installed,
            available_models=models,
            embedding_model_available=(
                self._embedding_model is not None and _normalize_model_name(self._embedding_model) in installed
            ),
        )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input text (same order), in a single batched call."""
        if self._embedding_model is None:
            raise LLMModelNotFoundError("No embedding model is configured")
        if not texts:
            return []

        data = await self._request(
            "POST",
            "/api/embed",
            model_name=self._embedding_model,
            json={"model": self._embedding_model, "input": texts, "truncate": True},
        )
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise LLMResponseError("Ollama returned an unexpected number of embeddings")
        return embeddings

    async def chat(
        self,
        prompt: str,
        system: str | None = None,
        *,
        json_schema: dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
    ) -> ChatResult:
        """Send a single-turn chat request and return the complete (non-streamed) answer.

        json_schema: when given, Ollama constrains the output to JSON matching this schema
                     ("structured outputs"), which makes extraction tasks reliable.
        options:     model parameters such as temperature or num_ctx.
        """
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "stream": False,
            # Qwen3 is a "thinking" model. Disabling thinking gives faster, direct
            # answers without <think> blocks; we can enable it per use case later.
            "think": False,
        }
        if json_schema is not None:
            payload["format"] = json_schema
        if options:
            payload["options"] = options

        data = await self._request("POST", "/api/chat", json=payload)

        content = data.get("message", {}).get("content")
        if not isinstance(content, str):
            raise LLMResponseError("Ollama response did not contain message content")

        total_ns = data.get("total_duration")
        return ChatResult(
            model=data.get("model", self._model),
            content=content.strip(),
            duration_ms=total_ns // 1_000_000 if isinstance(total_ns, int) else None,
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
        )

    async def _request(
        self, method: str, path: str, *, model_name: str | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        """Perform an HTTP call and translate transport/HTTP failures into LLM errors.

        Prompt contents are deliberately never logged: they may contain resume data.
        """
        started = time.perf_counter()
        try:
            response = await self._client.request(method, path, **kwargs)
        except httpx.TimeoutException as exc:
            logger.error("Ollama %s %s timed out", method, path)
            raise LLMTimeoutError("Ollama request timed out") from exc
        except httpx.RequestError as exc:
            logger.error("Ollama %s %s unreachable: %s", method, path, exc)
            raise LLMUnavailableError("Could not connect to Ollama") from exc

        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.debug("Ollama %s %s -> %s in %.0f ms", method, path, response.status_code, elapsed_ms)

        if response.status_code == 404:
            raise LLMModelNotFoundError(f"Model '{model_name or self._model}' is not available in Ollama")
        if response.is_error:
            logger.error("Ollama returned HTTP %s: %s", response.status_code, response.text[:500])
            raise LLMResponseError(f"Ollama returned HTTP {response.status_code}")

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMResponseError("Ollama returned invalid JSON") from exc
        if not isinstance(data, dict):
            raise LLMResponseError("Ollama returned an unexpected JSON structure")
        return data
