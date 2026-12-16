"""Domain errors raised by the LLM layer.

Services raise these; the API layer translates them into HTTP status codes.
That keeps HTTP concerns out of the service code.
"""


class LLMError(Exception):
    """Base class for all LLM-related failures."""


class LLMUnavailableError(LLMError):
    """Ollama could not be reached (not running, wrong URL, network issue)."""


class LLMTimeoutError(LLMError):
    """Ollama did not respond within the configured timeout."""


class LLMModelNotFoundError(LLMError):
    """The configured model is not pulled in Ollama."""


class LLMResponseError(LLMError):
    """Ollama returned an error status or a response we could not understand."""
