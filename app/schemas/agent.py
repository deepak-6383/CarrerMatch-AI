"""Schemas for the AI career agent (SOW Module 6)."""

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MESSAGE_MAX_CHARS = 2000


class Intent(StrEnum):
    """What the user wants. Each intent maps to a fixed path through the agent graph."""

    LIST_DOCUMENTS = "list_documents"  # "what have I uploaded?"
    ASK_DOCUMENTS = "ask_documents"  # a question answered from the documents (RAG)
    MATCH_JOB = "match_job"  # score one resume against one job
    FIND_BEST_JOB = "find_best_job"  # rank all saved jobs for a resume
    IMPROVE_FOR_JOB = "improve_for_job"  # what to improve for one job
    CAREER_PLAN = "career_plan"  # best job + what to improve for it (multi-step)
    PROGRESS_SUMMARY = "progress_summary"  # "how is my job search going?" (dashboard statistics)
    DELETE_RESUME = "delete_resume"  # consequential: needs confirmation
    DELETE_JOB = "delete_job_description"  # consequential: needs confirmation
    HELP = "help"  # "what can you do?"
    UNSUPPORTED = "unsupported"  # anything else


class AgentPlan(BaseModel):
    """What the planner LLM must return (enforced with Ollama structured output)."""

    intent: Intent
    resume_reference: str | None = Field(
        default=None, max_length=200, description="How the user referred to a resume, e.g. 'my latest resume'"
    )
    job_reference: str | None = Field(
        default=None, max_length=200, description="How the user referred to a job, e.g. 'the Nimbus job'"
    )


# ---------- API ----------


class AgentChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MESSAGE_MAX_CHARS)
    thread_id: uuid.UUID | None = Field(default=None, description="Continue a conversation; omit to start one")
    # Optional context, e.g. the resume/job currently open in the UI. Takes precedence over references.
    resume_id: uuid.UUID | None = None
    job_description_id: uuid.UUID | None = None

    @field_validator("message")
    @classmethod
    def strip_message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("The message must not be empty.")
        return value


class ConfirmRequest(BaseModel):
    approved: bool = Field(description="true to carry out the pending action, false to cancel it")


class PendingAction(BaseModel):
    action: Literal["delete_resume", "delete_job_description"]
    target_id: uuid.UUID
    target_name: str
    description: str = Field(description="What will happen if confirmed")
    expires_at: datetime


class AgentStep(BaseModel):
    """One node the agent ran, for transparency ("show your work")."""

    node: str
    detail: str


AgentStatus = Literal["completed", "awaiting_confirmation", "needs_clarification", "failed"]


class AgentReply(BaseModel):
    thread_id: uuid.UUID
    status: AgentStatus
    reply: str = Field(description="Markdown text for the user")
    intent: Intent | None
    pending_action: PendingAction | None = None
    steps: list[AgentStep]
    data: dict[str, Any] = Field(default_factory=dict, description="Structured tool results behind the reply")


class AgentMessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime


class AgentThreadSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str
    has_pending_action: bool
    created_at: datetime
    updated_at: datetime


class AgentThreadDetail(AgentThreadSummary):
    pending_action: PendingAction | None
    messages: list[AgentMessageOut]
