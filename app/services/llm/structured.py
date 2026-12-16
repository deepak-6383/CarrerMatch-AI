"""Schema-constrained extraction: turn free text into a validated Pydantic model with the LLM."""

import logging

from pydantic import BaseModel, ValidationError

from app.services.llm.exceptions import LLMResponseError
from app.services.llm.ollama_client import OllamaClient

logger = logging.getLogger(__name__)


async def extract_structured[T: BaseModel](
    llm: OllamaClient,
    *,
    text: str,
    output_model: type[T],
    json_schema: dict,
    system_prompt: str,
    text_label: str,
    max_chars: int,
    num_ctx: int,
) -> T:
    """Ask the LLM to fill `output_model` from `text`, constrained by `json_schema`.

    Raises LLMResponseError if the answer does not validate against the model.
    """
    llm_text = text[:max_chars]
    if len(text) > max_chars:
        logger.warning("%s truncated from %d to %d characters for the LLM", text_label, len(text), max_chars)

    result = await llm.chat(
        prompt=f"{text_label}:\n<<<\n{llm_text}\n>>>",
        system=system_prompt,
        json_schema=json_schema,
        # temperature 0: extraction should be deterministic, not creative.
        options={"temperature": 0, "num_ctx": num_ctx},
    )
    logger.info(
        "%s extracted by %s in %s ms (%s prompt / %s output tokens)",
        text_label,
        result.model,
        result.duration_ms,
        result.prompt_tokens,
        result.completion_tokens,
    )

    try:
        return output_model.model_validate_json(result.content)
    except ValidationError as exc:
        logger.warning("LLM output failed %s validation: %d error(s)", output_model.__name__, exc.error_count())
        raise LLMResponseError(f"LLM output did not match the {output_model.__name__} schema") from exc
