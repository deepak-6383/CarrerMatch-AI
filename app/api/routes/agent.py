"""AI Career Agent endpoints (SOW Module 6)."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, status

from app.api.dependencies import CurrentUserDep, get_agent_service
from app.schemas.agent import AgentChatRequest, AgentReply, AgentThreadDetail, AgentThreadSummary, ConfirmRequest
from app.services.agent.service import AgentService

router = APIRouter(prefix="/agent", tags=["Career Agent"])

ServiceDep = Annotated[AgentService, Depends(get_agent_service)]


@router.post(
    "/chat",
    response_model=AgentReply,
    summary="Send a message to the career agent",
    description=(
        "The agent plans with the LLM and acts through the app's services: list documents, answer "
        "questions from them, score a resume against one or all saved jobs and suggest improvements. "
        "Deletions are never carried out directly: the reply has `status: awaiting_confirmation` and a "
        "`pending_action`; call `POST /agent/threads/{thread_id}/confirm` to confirm or cancel it. "
        "Pass `thread_id` to continue a conversation."
    ),
)
async def chat(payload: AgentChatRequest, user: CurrentUserDep, service: ServiceDep) -> AgentReply:
    return await service.chat(user.id, payload)


@router.post(
    "/threads/{thread_id}/confirm",
    response_model=AgentReply,
    summary="Confirm or cancel the action the agent is waiting on",
)
async def confirm(thread_id: uuid.UUID, payload: ConfirmRequest, user: CurrentUserDep, service: ServiceDep) -> AgentReply:
    return await service.confirm(user.id, thread_id, payload.approved)


@router.get("/threads", response_model=list[AgentThreadSummary], summary="List my conversations")
async def list_threads(user: CurrentUserDep, service: ServiceDep) -> list[AgentThreadSummary]:
    return [AgentThreadSummary.model_validate(t) for t in await service.list_threads(user.id)]


@router.get("/threads/{thread_id}", response_model=AgentThreadDetail, summary="Get a conversation with its messages")
async def get_thread(thread_id: uuid.UUID, user: CurrentUserDep, service: ServiceDep) -> AgentThreadDetail:
    return AgentThreadDetail.model_validate(await service.get_thread_with_messages(user.id, thread_id))


@router.delete("/threads/{thread_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete a conversation")
async def delete_thread(thread_id: uuid.UUID, user: CurrentUserDep, service: ServiceDep) -> None:
    await service.delete_thread(user.id, thread_id)
