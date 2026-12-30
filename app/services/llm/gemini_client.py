"""Async client for the Google Gemini API (used when the app is deployed without Ollama).

Same interface as OllamaClient (see app.services.llm.base.LLMClient). Talks to the
Gemini REST API directly with the HTTP client the project already uses, so no extra SDK.

Security: the API key travels only in the `x-goog-api-key` header (never in URLs or logs),
and prompt contents are never logged because they may contain resume data.
"""

import asyncio
import copy
import logging
import time
from typing import Any

import httpx2 as httpx

from app.services.llm.exceptions import (
    LLMModelNotFoundError,
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from app.services.llm.ollama_client import ChatResult, OllamaHealth

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/"
EMBED_BATCH_LIMIT = 100  # batchEmbedContents accepts at most 100 requests per call
_RETRY_STATUSES = {429, 500, 503}  # rate limit / transient server errors


def inline_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Replace local `$ref`s with their `$defs` definitions.

    Pydantic schemas use $defs/$ref for nested models; inlining them keeps the schema
    within the subset every Gemini model version accepts.
    """
    defs = schema.get("$defs", {})

    def resolve(node: Any, seen: tuple[str, ...]) -> Any:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                name = ref.removeprefix("#/$defs/")
                if name in seen:
                    raise ValueError(f"Recursive schema reference '{name}' cannot be inlined")
                merged = {**copy.deepcopy(defs[name]), **{k: v for k, v in node.items() if k != "$ref"}}
                return resolve(merged, (*seen, name))
            return {k: resolve(v, seen) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [resolve(item, seen) for item in node]
        return node

    return resolve(schema, ())


# Constraint keywords that blow up Gemini's constrained-decoding grammar ("too many states").
# Dropping them is safe: every answer is still validated against the full Pydantic model.
_UNSERVABLE_KEYWORDS = frozenset(
    {
        "maxLength", "minLength", "maxItems", "minItems", "pattern", "format",
        "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "default", "title",
    }
)


def gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """The JSON schema as sent to Gemini: refs inlined, size/range/format constraints removed."""

    def strip(node: Any) -> Any:
        if isinstance(node, dict):
            # Keep property *names* even if they collide with a keyword (e.g. a field called "title").
            return {
                k: (dict((name, strip(sub)) for name, sub in v.items()) if k == "properties" else strip(v))
                for k, v in node.items()
                if k == "properties" or k not in _UNSERVABLE_KEYWORDS
            }
        if isinstance(node, list):
            return [strip(item) for item in node]
        return node

    return strip(inline_refs(schema))


class GeminiClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        embedding_model: str,
        *,
        embedding_dimensions: int,
        request_timeout: float,
        connect_timeout: float,
        base_url: str = DEFAULT_BASE_URL,
        max_retries: int = 2,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("A Gemini API key is required")
        self._model = model
        self._embedding_model = embedding_model
        self._dimensions = embedding_dimensions
        self._max_retries = max_retries
        # `transport` is only passed in tests, to fake Gemini without a network.
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers={"x-goog-api-key": api_key},
            timeout=httpx.Timeout(request_timeout, connect=connect_timeout),
            transport=transport,
        )

    @property
    def provider(self) -> str:
        return "gemini"

    @property
    def model(self) -> str:
        return self._model

    @property
    def embedding_model(self) -> str | None:
        return self._embedding_model

    async def aclose(self) -> None:
        await self._client.aclose()

    async def check_health(self) -> OllamaHealth:
        """Report whether the API key works and both models exist. Never raises."""
        try:
            # A model can be listed yet refuse generation (e.g. "no longer available to new users"),
            # so the chat model is probed with a one-token generation instead of a lookup.
            chat_ok = await self._available(
                "POST",
                f"models/{self._model}:generateContent",
                self._model,
                json={"contents": [{"parts": [{"text": "ping"}]}], "generationConfig": {"maxOutputTokens": 1}},
            )
            embed_ok = await self._available("GET", f"models/{self._embedding_model}", self._embedding_model)
        except (LLMUnavailableError, LLMTimeoutError, LLMResponseError) as exc:
            logger.warning("Gemini health check failed: %s", exc)
            return OllamaHealth(reachable=False, model_available=False)
        available = [m for m, ok in ((self._model, chat_ok), (self._embedding_model, embed_ok)) if ok]
        return OllamaHealth(
            reachable=True,
            model_available=chat_ok,
            available_models=available,
            embedding_model_available=embed_ok,
        )

    async def _available(self, method: str, path: str, name: str, **kwargs: Any) -> bool:
        try:
            await self._request(method, path, model_name=name, **kwargs)
        except LLMModelNotFoundError:
            return False
        return True

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding per input text (same order), batched 100 at a time."""
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH_LIMIT):
            batch = texts[start : start + EMBED_BATCH_LIMIT]
            data = await self._request(
                "POST",
                f"models/{self._embedding_model}:batchEmbedContents",
                model_name=self._embedding_model,
                json={
                    "requests": [
                        {
                            "model": f"models/{self._embedding_model}",
                            "content": {"parts": [{"text": text}]},
                            # Must match the database vector size (768, as with nomic-embed-text).
                            "outputDimensionality": self._dimensions,
                        }
                        for text in batch
                    ]
                },
            )
            embeddings = data.get("embeddings")
            if not isinstance(embeddings, list) or len(embeddings) != len(batch):
                raise LLMResponseError("Gemini returned an unexpected number of embeddings")
            for item in embeddings:
                values = item.get("values") if isinstance(item, dict) else None
                if not isinstance(values, list) or len(values) != self._dimensions:
                    raise LLMResponseError("Gemini returned an embedding of the wrong size")
                vectors.append(values)
        return vectors

    async def chat(
        self,
        prompt: str,
        system: str | None = None,
        *,
        json_schema: dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
    ) -> ChatResult:
        """Single-turn generation. json_schema constrains the answer to matching JSON.

        From `options` only `temperature` applies; Ollama-specific ones (num_ctx) are ignored.
        """
        generation_config: dict[str, Any] = {}
        if options and "temperature" in options:
            generation_config["temperature"] = options["temperature"]
        if json_schema is not None:
            generation_config["responseMimeType"] = "application/json"
            generation_config["responseJsonSchema"] = gemini_schema(json_schema)

        payload: dict[str, Any] = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        if generation_config:
            payload["generationConfig"] = generation_config

        started = time.perf_counter()
        data = await self._request("POST", f"models/{self._model}:generateContent", json=payload)
        duration_ms = int((time.perf_counter() - started) * 1000)

        block_reason = (data.get("promptFeedback") or {}).get("blockReason")
        if block_reason:
            raise LLMResponseError(f"Gemini blocked the prompt ({block_reason})")
        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise LLMResponseError("Gemini response contained no candidates")
        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        # Skip "thought" parts (model reasoning summaries); keep only the answer text.
        content = "".join(p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought"))
        if not content.strip():
            raise LLMResponseError(f"Gemini returned no text (finish reason: {candidate.get('finishReason')})")

        usage = data.get("usageMetadata") or {}
        return ChatResult(
            model=data.get("modelVersion", self._model),
            content=content.strip(),
            duration_ms=duration_ms,
            prompt_tokens=usage.get("promptTokenCount"),
            completion_tokens=usage.get("candidatesTokenCount"),
        )

    async def _request(
        self, method: str, path: str, *, model_name: str | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        """HTTP call with retries on rate limits/transient errors, mapped to LLM errors."""
        for attempt in range(self._max_retries + 1):
            try:
                response = await self._client.request(method, path, **kwargs)
            except httpx.TimeoutException as exc:
                logger.error("Gemini %s %s timed out", method, path.split(":")[0])
                raise LLMTimeoutError("Gemini request timed out") from exc
            except httpx.RequestError as exc:
                logger.error("Gemini %s %s unreachable: %s", method, path.split(":")[0], type(exc).__name__)
                raise LLMUnavailableError("Could not connect to Gemini") from exc

            if response.status_code in _RETRY_STATUSES and attempt < self._max_retries:
                delay = 5 * (attempt + 1)
                logger.warning("Gemini HTTP %s, retrying in %s s", response.status_code, delay)
                await asyncio.sleep(delay)
                continue
            break

        status_code = response.status_code
        if status_code == 404:
            raise LLMModelNotFoundError(f"Gemini model '{model_name or self._model}' was not found")
        if status_code in (401, 403):
            logger.error("Gemini rejected the API key (HTTP %s)", status_code)
            raise LLMUnavailableError("Gemini rejected the API key")
        if status_code == 429:
            logger.error("Gemini rate limit / free-tier quota exceeded")
            raise LLMUnavailableError("Gemini rate limit exceeded")
        if response.is_error:
            # Google error bodies describe the problem (e.g. an invalid schema) and never echo the key.
            logger.error("Gemini returned HTTP %s: %s", status_code, response.text[:500])
            if status_code >= 500:
                raise LLMUnavailableError(f"Gemini returned HTTP {status_code}")
            raise LLMResponseError(f"Gemini returned HTTP {status_code}")

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMResponseError("Gemini returned invalid JSON") from exc
        if not isinstance(data, dict):
            raise LLMResponseError("Gemini returned an unexpected JSON structure")
        return data
