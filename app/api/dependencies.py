"""Reusable FastAPI dependencies shared across routers."""

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.db.models.user import User
from app.services.agent.service import AgentService
from app.services.application.service import ApplicationService
from app.services.dashboard import DashboardService
from app.services.interview.service import InterviewService
from app.services.job_description.parser import JobDescriptionParser
from app.services.job_description.service import JobDescriptionService
from app.services.llm.ollama_client import OllamaClient
from app.services.matching.service import MatchService
from app.services.rag.assistant import CareerAssistant
from app.services.resume.parser import ResumeParser
from app.services.resume.service import ResumeService
from app.services.resume_analysis.service import ResumeAnalysisService
from app.services.users import get_or_create_user

SettingsDep = Annotated[Settings, Depends(get_settings)]


def get_ollama_client(request: Request) -> OllamaClient:
    """Return the shared Ollama client created in the app lifespan."""
    return request.app.state.ollama_client


def get_db_engine(request: Request) -> AsyncEngine | None:
    """Return the shared engine, or None when DATABASE_URL is not configured."""
    return request.app.state.db_engine


def get_session_factory(request: Request) -> async_sessionmaker[AsyncSession]:
    """Session factory for work that outlives the request (background tasks)."""
    session_factory = request.app.state.db_session_factory
    if session_factory is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Database is not configured.")
    return session_factory


async def get_db_session(
    session_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_session_factory)],
) -> AsyncIterator[AsyncSession]:
    """Provide one AsyncSession per request; it is closed automatically afterwards."""
    async with session_factory() as session:
        yield session


SessionDep = Annotated[AsyncSession, Depends(get_db_session)]


async def get_current_user(session: SessionDep, settings: SettingsDep) -> User:
    """Return the user making the request.

    Version 1 is single-user: everyone acts as the configured default user, created
    on first use. Real authentication (Version 2) only needs to replace this function.
    """
    return await get_or_create_user(session, settings.default_user_email)


CurrentUserDep = Annotated[User, Depends(get_current_user)]


def get_resume_service(session: SessionDep, settings: SettingsDep) -> ResumeService:
    return ResumeService(session, settings)


def get_resume_parser(
    llm: Annotated[OllamaClient, Depends(get_ollama_client)], settings: SettingsDep
) -> ResumeParser:
    return ResumeParser(llm, max_chars=settings.resume_llm_max_chars, num_ctx=settings.ollama_num_ctx)


def get_job_description_service(session: SessionDep) -> JobDescriptionService:
    return JobDescriptionService(session)


def get_job_description_parser(
    llm: Annotated[OllamaClient, Depends(get_ollama_client)], settings: SettingsDep
) -> JobDescriptionParser:
    return JobDescriptionParser(
        llm, max_chars=settings.job_description_llm_max_chars, num_ctx=settings.ollama_num_ctx
    )


def get_match_service(
    session: SessionDep, llm: Annotated[OllamaClient, Depends(get_ollama_client)], settings: SettingsDep
) -> MatchService:
    return MatchService(session, llm, settings)


def get_career_assistant(
    session: SessionDep, llm: Annotated[OllamaClient, Depends(get_ollama_client)], settings: SettingsDep
) -> CareerAssistant:
    return CareerAssistant(session, llm, settings)


def get_agent_service(
    session: SessionDep, llm: Annotated[OllamaClient, Depends(get_ollama_client)], settings: SettingsDep
) -> AgentService:
    return AgentService(session, llm, settings)


def get_resume_analysis_service(
    session: SessionDep, llm: Annotated[OllamaClient, Depends(get_ollama_client)], settings: SettingsDep
) -> ResumeAnalysisService:
    return ResumeAnalysisService(session, llm, settings)


def get_interview_service(
    session: SessionDep, llm: Annotated[OllamaClient, Depends(get_ollama_client)], settings: SettingsDep
) -> InterviewService:
    return InterviewService(session, llm, settings)


def get_dashboard_service(session: SessionDep) -> DashboardService:
    return DashboardService(session)


def get_application_service(session: SessionDep) -> ApplicationService:
    return ApplicationService(session)


def require_non_production(settings: SettingsDep) -> None:
    """Hide developer-only endpoints in production (respond as if they don't exist)."""
    if settings.app_env == "production":
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not Found")
