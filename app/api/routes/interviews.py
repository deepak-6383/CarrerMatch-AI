"""AI Interview Preparation endpoints (SOW Module 9)."""

import uuid
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.dependencies import (
    CurrentUserDep,
    SettingsDep,
    get_interview_service,
    get_ollama_client,
    get_session_factory,
)
from app.schemas.interview import AnswerSubmit, InterviewCreate, InterviewDetail, InterviewSummary
from app.services.interview.service import InterviewService, run_interview_generation, to_detail, to_summary
from app.services.llm.ollama_client import OllamaClient

router = APIRouter(prefix="/interviews", tags=["Interview Prep"])

ServiceDep = Annotated[InterviewService, Depends(get_interview_service)]
SessionFactoryDep = Annotated[async_sessionmaker[AsyncSession], Depends(get_session_factory)]
LLMDep = Annotated[OllamaClient, Depends(get_ollama_client)]


@router.post(
    "",
    response_model=InterviewDetail,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start a mock interview",
    description=(
        "Creates an interview for a parsed resume (and optionally a parsed job description). "
        "Questions are generated in the background (about 1-3 minutes): poll `GET /interviews/{id}` "
        "until `status` is `ready` or `failed`."
    ),
)
async def create_interview(
    payload: InterviewCreate,
    user: CurrentUserDep,
    service: ServiceDep,
    session_factory: SessionFactoryDep,
    llm: LLMDep,
    settings: SettingsDep,
    background_tasks: BackgroundTasks,
) -> InterviewDetail:
    interview = await service.create(user.id, payload)
    background_tasks.add_task(run_interview_generation, interview.id, session_factory, llm, settings)
    return to_detail(interview)


@router.post(
    "/{interview_id}/retry",
    response_model=InterviewDetail,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Retry question generation after a failure",
)
async def retry_interview(
    interview_id: uuid.UUID,
    user: CurrentUserDep,
    service: ServiceDep,
    session_factory: SessionFactoryDep,
    llm: LLMDep,
    settings: SettingsDep,
    background_tasks: BackgroundTasks,
) -> InterviewDetail:
    interview = await service.retry(user.id, interview_id)
    background_tasks.add_task(run_interview_generation, interview.id, session_factory, llm, settings)
    return to_detail(interview)


@router.get("", response_model=list[InterviewSummary], summary="List mock interviews, newest first")
async def list_interviews(
    user: CurrentUserDep, service: ServiceDep, resume_id: Annotated[uuid.UUID | None, Query()] = None
) -> list[InterviewSummary]:
    return [to_summary(i) for i in await service.list_interviews(user.id, resume_id)]


@router.get(
    "/{interview_id}",
    response_model=InterviewDetail,
    summary="Get an interview with its questions, evaluations and preparation topics",
)
async def get_interview(interview_id: uuid.UUID, user: CurrentUserDep, service: ServiceDep) -> InterviewDetail:
    return to_detail(await service.get(user.id, interview_id))


@router.put(
    "/{interview_id}/questions/{question_id}/answer",
    response_model=InterviewDetail,
    summary="Answer a question and get it evaluated",
    description="The AI judges the answer against the question's criteria (can take up to a minute). Answering again replaces the earlier answer.",
)
async def answer_question(
    interview_id: uuid.UUID, question_id: uuid.UUID, payload: AnswerSubmit, user: CurrentUserDep, service: ServiceDep
) -> InterviewDetail:
    return to_detail(await service.answer(user.id, interview_id, question_id, payload.answer))


@router.delete("/{interview_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete an interview")
async def delete_interview(interview_id: uuid.UUID, user: CurrentUserDep, service: ServiceDep) -> None:
    await service.delete(user.id, interview_id)
