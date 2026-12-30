"""LLM endpoints: provider health check and a developer test-generation endpoint."""

from typing import Annotated

from fastapi import APIRouter, Depends, Response, status

from app.api.dependencies import get_ollama_client, require_non_production
from app.schemas.llm import GenerateRequest, GenerateResponse, LLMHealthResponse
from app.services.llm.base import LLMClient

router = APIRouter(prefix="/llm", tags=["LLM"])

OllamaDep = Annotated[LLMClient, Depends(get_ollama_client)]


@router.get(
    "/health",
    response_model=LLMHealthResponse,
    summary="Check LLM provider reachability and model availability",
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": LLMHealthResponse}},
)
async def llm_health(response: Response, client: OllamaDep) -> LLMHealthResponse:
    health = await client.check_health()

    if not health.reachable:
        overall = "unavailable"
    elif not health.model_available or not health.embedding_model_available:
        overall = "degraded"
    else:
        overall = "ok"

    if overall != "ok":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return LLMHealthResponse(
        status=overall,
        provider=client.provider,
        ollama_reachable=health.reachable,
        model=client.model,
        model_available=health.model_available,
        embedding_model=client.embedding_model,
        embedding_model_available=health.embedding_model_available,
        available_models=health.available_models,
    )


@router.post(
    "/generate",
    response_model=GenerateResponse,
    summary="Send a test prompt to the local LLM (disabled in production)",
    dependencies=[Depends(require_non_production)],
)
async def generate(payload: GenerateRequest, client: OllamaDep) -> GenerateResponse:
    result = await client.chat(prompt=payload.prompt, system=payload.system)
    return GenerateResponse(
        model=result.model,
        response=result.content,
        duration_ms=result.duration_ms,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
    )
