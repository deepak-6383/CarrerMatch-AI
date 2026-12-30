"""The interface every LLM provider client implements (Ollama locally, Gemini when deployed).

Services depend on this Protocol, not on a concrete client, so the provider is chosen
in one place (app.main) from the LLM_PROVIDER setting.
"""

from typing import Any, Protocol

from app.services.llm.ollama_client import ChatResult, OllamaHealth

LLMHealth = OllamaHealth  # same shape for every provider


class LLMClient(Protocol):
    @property
    def provider(self) -> str: ...

    @property
    def model(self) -> str: ...

    @property
    def embedding_model(self) -> str | None: ...

    async def aclose(self) -> None: ...

    async def check_health(self) -> LLMHealth: ...

    async def embed(self, texts: list[str]) -> list[list[float]]: ...

    async def chat(
        self,
        prompt: str,
        system: str | None = None,
        *,
        json_schema: dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
    ) -> ChatResult: ...
