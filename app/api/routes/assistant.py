"""RAG-Based Career Assistant endpoints (SOW Module 5)."""

from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import CurrentUserDep, get_career_assistant
from app.schemas.assistant import AskRequest, AssistantAnswer, IndexResult
from app.services.rag.assistant import CareerAssistant

router = APIRouter(prefix="/assistant", tags=["Career Assistant"])

AssistantDep = Annotated[CareerAssistant, Depends(get_career_assistant)]


@router.post(
    "/ask",
    response_model=AssistantAnswer,
    summary="Ask a question about your resumes and job descriptions",
    description=(
        "Answers only from your own documents, citing the excerpts used (`sources`). "
        "If they don't contain the answer, `insufficient_context` is true. Optionally limit the "
        "search to one resume and/or one job description. New documents are indexed automatically."
    ),
)
async def ask(payload: AskRequest, user: CurrentUserDep, assistant: AssistantDep) -> AssistantAnswer:
    return await assistant.ask(user.id, payload)


@router.post(
    "/index",
    response_model=IndexResult,
    summary="Index new documents for the assistant",
    description="Optional: `/ask` does this automatically. Useful to prepare documents ahead of time.",
)
async def index(user: CurrentUserDep, assistant: AssistantDep) -> IndexResult:
    return await assistant.index(user.id)
