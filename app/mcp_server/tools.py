"""MCP tools: job management, progress and interview practice for external AI clients (SOW Module 7).

Every tool:
  1. gets its arguments validated by the SDK against the JSON schema built from the type hints
     (wrong types / out-of-range values never reach our code),
  2. checks the token's scope (read or write) and acts only on the token user's data,
  3. calls the same services as the REST API (no business logic is duplicated here),
  4. returns a Pydantic model, which the SDK sends as structured JSON with an output schema.

Expected failures (not found, invalid status change, AI unavailable) are raised as ToolError:
the AI client receives a clear message it can act on. Unexpected errors are logged and the
client only gets a generic message (the SDK withholds the details).
"""

import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.exceptions import AppError
from app.db.models.job_application import ApplicationStatus
from app.db.models.user import User
from app.mcp_server.auth import READ_SCOPE, WRITE_SCOPE, require_scope
from app.schemas.application import (
    EVENT_NOTE_MAX,
    NAME_MAX,
    NOTES_MAX,
    ApplicationCreate,
    ApplicationDetail,
    ApplicationOut,
    ApplicationUpdate,
)
from app.schemas.dashboard import DashboardData
from app.schemas.interview import InterviewDetail, InterviewSummary
from app.services.agent.tools import AgentTools, DocumentInfo, MatchOutcome
from app.services.dashboard import DashboardService
from app.services.application.service import ApplicationService
from app.services.interview.service import InterviewService, to_detail, to_summary
from app.services.llm.exceptions import LLMError, LLMTimeoutError
from app.services.llm.ollama_client import OllamaClient
from app.services.users import get_or_create_user

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolDeps:
    """Shared resources the tools use (created once in the app lifespan)."""

    settings: Settings
    session_factory: async_sessionmaker[AsyncSession]
    llm: OllamaClient


# ---------- structured results ----------


class DocumentList(BaseModel):
    resumes: list[DocumentInfo]
    job_descriptions: list[DocumentInfo]


class ApplicationList(BaseModel):
    count: int
    applications: list[ApplicationOut]


class InterviewList(BaseModel):
    count: int
    interviews: list[InterviewSummary]


class DeleteResult(BaseModel):
    deleted: bool
    requires_confirmation: bool
    message: str
    application: ApplicationOut


# ---------- helpers ----------


def _validation_message(exc: ValidationError) -> str:
    parts = []
    for error in exc.errors():
        location = ".".join(str(p) for p in error["loc"])
        parts.append(f"{location}: {error['msg']}" if location else error["msg"])
    return "Invalid input - " + "; ".join(parts)


@asynccontextmanager
async def _session_for(deps: ToolDeps, scope: str) -> AsyncIterator[tuple[AsyncSession, User]]:
    """Check the scope, open a database session and resolve the token's user.

    Translates expected errors into ToolError messages for the AI client.
    """
    token = require_scope(scope)
    try:
        async with deps.session_factory() as session:
            assert token.subject is not None
            user = await get_or_create_user(session, token.subject)
            yield session, user
    except AppError as exc:
        raise ToolError(exc.message) from exc
    except ValidationError as exc:
        raise ToolError(_validation_message(exc)) from exc
    except LLMTimeoutError as exc:
        raise ToolError("The AI model took too long to respond. Try again.") from exc
    except LLMError as exc:
        logger.warning("MCP tool: AI model error: %s", exc)
        raise ToolError("The AI model service is unavailable. Make sure Ollama is running.") from exc


# Parameter types: the SDK turns these into the tool's JSON input schema.
ApplicationId = Annotated[uuid.UUID, Field(description="Application id (from list_applications)")]
InterviewId = Annotated[uuid.UUID, Field(description="Interview id (from list_interviews)")]
OptionalNote = Annotated[str | None, Field(max_length=EVENT_NOTE_MAX, description="Short note for the history")]


def register_tools(server: MCPServer, deps: ToolDeps) -> None:
    read_only = ToolAnnotations(read_only_hint=True, open_world_hint=False)

    @server.tool(annotations=read_only)
    async def list_documents() -> DocumentList:
        """List the user's resumes and job descriptions (ids, names, analysis status), newest first.

        Use the ids with get_match_score and create_application.
        """
        async with _session_for(deps, READ_SCOPE) as (session, user):
            resumes, jobs = await AgentTools(session, deps.llm, deps.settings).list_documents(user.id)
            return DocumentList(resumes=resumes, job_descriptions=jobs)

    @server.tool(annotations=ToolAnnotations(read_only_hint=False, idempotent_hint=True, open_world_hint=False))
    async def get_match_score(
        resume_id: Annotated[uuid.UUID, Field(description="Resume id (from list_documents)")],
        job_description_id: Annotated[uuid.UUID, Field(description="Job description id (from list_documents)")],
    ) -> MatchOutcome:
        """Score how well a resume matches a job description (0-100) with matched and missing skills
        and improvement recommendations.

        Reuses the stored result if both documents are unchanged; otherwise computes it with the
        CareerMatch engine (skills, experience, semantic similarity, requirements). Both documents
        must have finished AI analysis.
        """
        async with _session_for(deps, READ_SCOPE) as (session, user):
            tools = AgentTools(session, deps.llm, deps.settings)
            return await tools.get_or_compute_match(user.id, resume_id, job_description_id)

    @server.tool(annotations=read_only)
    async def list_applications(
        status: Annotated[ApplicationStatus | None, Field(description="Only applications with this status")] = None,
    ) -> ApplicationList:
        """List the user's tracked job applications, most recently updated first."""
        async with _session_for(deps, READ_SCOPE) as (session, user):
            applications = await ApplicationService(session).list_applications(user.id, status)
            items = [ApplicationOut.model_validate(a) for a in applications]
            return ApplicationList(count=len(items), applications=items)

    @server.tool(annotations=read_only)
    async def get_application(application_id: ApplicationId) -> ApplicationDetail:
        """Get one application with its full status history and the statuses it can move to next."""
        async with _session_for(deps, READ_SCOPE) as (session, user):
            return ApplicationDetail.model_validate(
                await ApplicationService(session).get_application(user.id, application_id)
            )

    @server.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False))
    async def create_application(
        job_description_id: Annotated[
            uuid.UUID | None, Field(description="Analyzed job description to link; company and title are copied")
        ] = None,
        company_name: Annotated[
            str | None, Field(max_length=NAME_MAX, description="Required if no job_description_id")
        ] = None,
        job_title: Annotated[str | None, Field(max_length=NAME_MAX, description="Required if no job_description_id")] = None,
        status: Annotated[ApplicationStatus, Field(description="Initial status")] = ApplicationStatus.SAVED,
        resume_id: Annotated[uuid.UUID | None, Field(description="Resume used for this application")] = None,
        applied_on: Annotated[date | None, Field(description="YYYY-MM-DD; defaults to today if applied")] = None,
        follow_up_on: Annotated[date | None, Field(description="YYYY-MM-DD: when to follow up")] = None,
        job_url: Annotated[str | None, Field(max_length=2000, description="Job posting URL")] = None,
        notes: Annotated[str | None, Field(max_length=NOTES_MAX)] = None,
    ) -> ApplicationDetail:
        """Start tracking a job application. One application per job description."""
        async with _session_for(deps, WRITE_SCOPE) as (session, user):
            payload = ApplicationCreate.model_validate(
                {
                    "job_description_id": job_description_id,
                    "company_name": company_name,
                    "job_title": job_title,
                    "status": status,
                    "resume_id": resume_id,
                    "applied_on": applied_on,
                    "follow_up_on": follow_up_on,
                    "job_url": job_url,
                    "notes": notes,
                }
            )
            return ApplicationDetail.model_validate(await ApplicationService(session).create(user.id, payload))

    @server.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False))
    async def update_application_status(
        application_id: ApplicationId,
        status: Annotated[ApplicationStatus, Field(description="New status; must be one of allowed_next_statuses")],
        note: OptionalNote = None,
    ) -> ApplicationDetail:
        """Move an application to its next status (e.g. applied -> interviewing). The change is
        recorded in the history. Invalid moves (e.g. offer -> saved) are refused."""
        async with _session_for(deps, WRITE_SCOPE) as (session, user):
            application = await ApplicationService(session).change_status(user.id, application_id, status, note)
            return ApplicationDetail.model_validate(application)

    @server.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False))
    async def update_application_details(
        application_id: ApplicationId,
        follow_up_on: Annotated[date | None, Field(description="YYYY-MM-DD: when to follow up")] = None,
        applied_on: Annotated[date | None, Field(description="YYYY-MM-DD")] = None,
        notes: Annotated[str | None, Field(max_length=NOTES_MAX, description="Replaces the current notes")] = None,
        job_url: Annotated[str | None, Field(max_length=2000)] = None,
    ) -> ApplicationDetail:
        """Update an application's follow-up date, application date, notes or URL.
        Only the fields given are changed. Use update_application_status to change the status."""
        given = {
            k: v
            for k, v in {
                "follow_up_on": follow_up_on, "applied_on": applied_on, "notes": notes, "job_url": job_url
            }.items()
            if v is not None
        }  # fmt: skip
        async with _session_for(deps, WRITE_SCOPE) as (session, user):
            payload = ApplicationUpdate.model_validate(given)
            application = await ApplicationService(session).update(user.id, application_id, payload)
            return ApplicationDetail.model_validate(application)

    @server.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=False))
    async def delete_application(
        application_id: ApplicationId,
        confirm: Annotated[
            bool, Field(description="Must be true to delete. Ask the user first; call without it to preview.")
        ] = False,
    ) -> DeleteResult:
        """Permanently delete an application and its history.

        Consequential: first call without confirm to see what would be deleted, ask the user,
        and only then call again with confirm=true.
        """
        async with _session_for(deps, WRITE_SCOPE) as (session, user):
            service = ApplicationService(session)
            application = ApplicationOut.model_validate(await service.get_application(user.id, application_id))
            label = f"{application.job_title} at {application.company_name} ({application.status})"
            if not confirm:
                return DeleteResult(
                    deleted=False,
                    requires_confirmation=True,
                    message=f"Not deleted. Ask the user to confirm deleting '{label}', then call again with confirm=true.",
                    application=application,
                )
            await service.delete(user.id, application_id)
            logger.info("MCP: application %s deleted after confirmation", application_id)
            return DeleteResult(
                deleted=True, requires_confirmation=False, message=f"Deleted '{label}'.", application=application
            )

    @server.tool(annotations=read_only)
    async def get_dashboard() -> DashboardData:
        """Job search overview: resume quality score, analyzed jobs, match scores, application counts
        (saved, applied, interviews, accepted, rejected), skill gaps of the latest resume, interview
        practice scores and recent activity. All numbers are computed from stored data (no AI).
        """
        async with _session_for(deps, READ_SCOPE) as (session, user):
            return await DashboardService(session).get(user.id)

    @server.tool(annotations=read_only)
    async def list_interviews(
        resume_id: Annotated[uuid.UUID | None, Field(description="Only interviews for this resume")] = None,
    ) -> InterviewList:
        """List the user's mock interviews (newest first) with progress and average answer score."""
        async with _session_for(deps, READ_SCOPE) as (session, user):
            interviews = await InterviewService(session, deps.llm, deps.settings).list_interviews(user.id, resume_id)
            items = [to_summary(i) for i in interviews]
            return InterviewList(count=len(items), interviews=items)

    @server.tool(annotations=read_only)
    async def get_interview(interview_id: InterviewId) -> InterviewDetail:
        """Get one mock interview: questions, model answers, the user's answers with their evaluations,
        and the topics that need more preparation.
        """
        async with _session_for(deps, READ_SCOPE) as (session, user):
            return to_detail(await InterviewService(session, deps.llm, deps.settings).get(user.id, interview_id))
