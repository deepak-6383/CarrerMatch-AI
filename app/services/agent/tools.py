"""The agent's tools: thin adapters over the services built in earlier phases.

The agent never touches the database or the models directly. Every action goes through
the same services the REST API uses, with the same validation and per-user ownership checks.
"""

import logging
import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload

from app.core.config import Settings
from app.db.base import ParseStatus
from app.db.models.job_description import JobDescription
from app.db.models.match_result import MatchResult
from app.db.models.resume import Resume
from app.schemas.assistant import AskRequest, AssistantAnswer
from app.schemas.dashboard import DashboardData
from app.schemas.match import MatchResultData, Recommendation
from app.services.dashboard import DashboardService
from app.services.job_description.service import JobDescriptionService
from app.services.llm.ollama_client import OllamaClient
from app.services.matching.service import MatchService
from app.services.rag.assistant import CareerAssistant
from app.services.resume.service import ResumeService

logger = logging.getLogger(__name__)


class DocumentInfo(BaseModel):
    id: uuid.UUID
    kind: Literal["resume", "job_description"]
    name: str
    status: str
    created_at: datetime

    @property
    def is_parsed(self) -> bool:
        return self.status == ParseStatus.PARSED


class MatchOutcome(BaseModel):
    match_id: uuid.UUID
    resume_id: uuid.UUID
    job_description_id: uuid.UUID
    resume_name: str
    job_name: str
    overall_score: int
    rating: str
    summary: str
    matched_skills: list[str]
    missing_mandatory_skills: list[str]
    missing_preferred_skills: list[str]
    recommendations: list[Recommendation]
    reused_existing: bool  # True if an up-to-date stored match was used instead of recomputing


def job_name(title: str | None, company: str | None, created_at: datetime) -> str:
    name = " at ".join(filter(None, [title, company]))
    return name or f"Untitled job description ({created_at:%d %b %Y})"


def _outcome(match: MatchResult, reused: bool) -> MatchOutcome:
    result = MatchResultData.model_validate(match.result)
    return MatchOutcome(
        match_id=match.id,
        resume_id=match.resume_id,
        job_description_id=match.job_description_id,
        resume_name=match.resume_filename,
        job_name=job_name(match.job_title, match.company_name, match.job_description.created_at),
        overall_score=result.overall_score,
        rating=result.rating,
        summary=result.summary,
        matched_skills=[s.skill for s in result.matched_skills],
        missing_mandatory_skills=[s.skill for s in result.missing_skills if s.importance == "mandatory"],
        missing_preferred_skills=[s.skill for s in result.missing_skills if s.importance == "preferred"],
        recommendations=result.recommendations,
        reused_existing=reused,
    )


class AgentTools:
    def __init__(self, session: AsyncSession, llm: OllamaClient, settings: Settings) -> None:
        self._session = session
        self._llm = llm
        self._settings = settings

    async def list_documents(self, user_id: uuid.UUID) -> tuple[list[DocumentInfo], list[DocumentInfo]]:
        """The user's resumes and job descriptions, newest first."""
        resumes = await self._session.execute(
            select(Resume.id, Resume.original_filename, Resume.status, Resume.created_at)
            .where(Resume.user_id == user_id)
            .order_by(Resume.created_at.desc())
        )
        jobs = await self._session.execute(
            select(
                JobDescription.id,
                JobDescription.parsed_data["job_title"].astext,
                JobDescription.parsed_data["company_name"].astext,
                JobDescription.status,
                JobDescription.created_at,
            )
            .where(JobDescription.user_id == user_id)
            .order_by(JobDescription.created_at.desc())
        )
        return (
            [DocumentInfo(id=i, kind="resume", name=n, status=s, created_at=c) for i, n, s, c in resumes],
            [
                DocumentInfo(id=i, kind="job_description", name=job_name(t, co, c), status=s, created_at=c)
                for i, t, co, s, c in jobs
            ],
        )

    async def match(self, user_id: uuid.UUID, resume_id: uuid.UUID, job_id: uuid.UUID) -> MatchOutcome:
        """Compute (or recompute) the match between a resume and a job (Phase 4 engine)."""
        match = await MatchService(self._session, self._llm, self._settings).create_or_update(user_id, resume_id, job_id)
        return _outcome(match, reused=False)

    async def get_or_compute_match(self, user_id: uuid.UUID, resume_id: uuid.UUID, job_id: uuid.UUID) -> MatchOutcome:
        """The stored match if it is still up to date, otherwise a freshly computed one."""
        stored = await self._session.scalar(
            select(MatchResult)
            .options(joinedload(MatchResult.resume), joinedload(MatchResult.job_description))
            .where(
                MatchResult.user_id == user_id,
                MatchResult.resume_id == resume_id,
                MatchResult.job_description_id == job_id,
            )
        )
        if stored is not None and not stored.is_stale:
            return _outcome(stored, reused=True)
        return await self.match(user_id, resume_id, job_id)

    async def rank_jobs(
        self, user_id: uuid.UUID, resume_id: uuid.UUID, jobs: list[DocumentInfo]
    ) -> list[MatchOutcome]:
        """Score the resume against each job, best first. Up-to-date stored matches are reused."""
        existing = {
            m.job_description_id: m
            for m in await self._session.scalars(
                select(MatchResult)
                .options(joinedload(MatchResult.resume), joinedload(MatchResult.job_description))
                .where(MatchResult.user_id == user_id, MatchResult.resume_id == resume_id)
            )
        }
        outcomes = []
        for job in jobs:
            stored = existing.get(job.id)
            if stored is not None and not stored.is_stale:
                outcomes.append(_outcome(stored, reused=True))
            else:
                outcomes.append(await self.match(user_id, resume_id, job.id))
        return sorted(outcomes, key=lambda o: o.overall_score, reverse=True)

    async def ask(
        self, user_id: uuid.UUID, question: str, resume_id: uuid.UUID | None, job_id: uuid.UUID | None
    ) -> AssistantAnswer:
        """Answer from the user's documents with citations (Phase 5 RAG assistant)."""
        request = AskRequest(question=question[:1000], resume_id=resume_id, job_description_id=job_id)
        return await CareerAssistant(self._session, self._llm, self._settings).ask(user_id, request)

    async def delete_resume(self, user_id: uuid.UUID, resume_id: uuid.UUID) -> None:
        await ResumeService(self._session, self._settings).delete_resume(user_id, resume_id)

    async def delete_job_description(self, user_id: uuid.UUID, job_id: uuid.UUID) -> None:
        await JobDescriptionService(self._session).delete_job_description(user_id, job_id)

    async def progress(self, user_id: uuid.UUID) -> DashboardData:
        """Job search statistics: the same numbers as the dashboard (computed in the database, no AI)."""
        return await DashboardService(self._session).get(user_id)
