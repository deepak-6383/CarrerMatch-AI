"""Match business logic: load a parsed resume and job description, score them, store the result."""

import asyncio
import logging
import time
import uuid
from datetime import UTC, datetime

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload

from app.core.config import Settings
from app.core.exceptions import ConflictError, NotFoundError
from app.db.base import ParseStatus, utc_now
from app.db.models.job_description import JobDescription
from app.db.models.match_result import MatchResult
from app.db.models.resume import Resume
from app.schemas.job_description import JobDescriptionData
from app.schemas.resume import ResumeData
from app.services.llm.base import LLMClient
from app.services.matching.engine import compute_match, semantic_texts
from app.services.matching.semantic import SimilarityThresholds, build_semantic_index

logger = logging.getLogger(__name__)

_WITH_DOCUMENTS = (joinedload(MatchResult.resume), joinedload(MatchResult.job_description))


class MatchService:
    def __init__(self, session: AsyncSession, llm: LLMClient, settings: Settings) -> None:
        self._session = session
        self._llm = llm
        self._settings = settings

    async def create_or_update(self, user_id: uuid.UUID, resume_id: uuid.UUID, job_id: uuid.UUID) -> MatchResult:
        """Compute (or recompute) the match between a resume and a job description."""
        resume = await self._session.scalar(select(Resume).where(Resume.id == resume_id, Resume.user_id == user_id))
        if resume is None:
            raise NotFoundError("Resume not found.")
        job = await self._session.scalar(
            select(JobDescription).where(JobDescription.id == job_id, JobDescription.user_id == user_id)
        )
        if job is None:
            raise NotFoundError("Job description not found.")

        resume_data = _parsed(resume, ResumeData, "resume")
        job_data = _parsed(job, JobDescriptionData, "job description")

        started = time.perf_counter()
        queries, documents = semantic_texts(resume_data, job_data)
        semantic, warning = await build_semantic_index(
            self._llm,
            queries,
            documents,
            query_prefix=self._settings.embedding_query_prefix,
            document_prefix=self._settings.embedding_document_prefix,
            thresholds=SimilarityThresholds(
                supported=self._settings.match_evidence_supported,
                partial=self._settings.match_evidence_partial,
                skill=self._settings.match_skill_similarity,
            ),
        )
        # Pure CPU work (string matching, cosine similarities): keep it off the event loop.
        result = await asyncio.to_thread(
            compute_match,
            resume_data,
            resume.extracted_text,
            job_data,
            job.raw_text,
            semantic,
            today=datetime.now(UTC).date(),
            warnings=[warning] if warning else [],
        )
        logger.info(
            "Match resume=%s job=%s score=%d semantic=%s (%.1fs)",
            resume.id, job.id, result.overall_score, semantic.available, time.perf_counter() - started,
        )  # fmt: skip

        match = await self._session.scalar(
            select(MatchResult).where(MatchResult.resume_id == resume.id, MatchResult.job_description_id == job.id)
        )
        if match is None:
            match = MatchResult(user_id=user_id, resume_id=resume.id, job_description_id=job.id)
            self._session.add(match)
        match.overall_score = result.overall_score
        match.result = result.model_dump(mode="json")
        match.embedding_model = self._llm.embedding_model if semantic.available else None
        # Set explicitly: if the result is unchanged SQLAlchemy skips the UPDATE, but the
        # match was still re-checked now (used to decide whether it is stale).
        match.updated_at = utc_now()
        try:
            await self._session.commit()
        except IntegrityError as exc:  # the same pair computed twice at the same moment
            await self._session.rollback()
            raise ConflictError("This match is already being computed. Try again in a moment.") from exc
        return await self.get_match(user_id, match.id)

    async def list_matches(
        self, user_id: uuid.UUID, resume_id: uuid.UUID | None = None, job_id: uuid.UUID | None = None
    ) -> list[MatchResult]:
        query = select(MatchResult).options(*_WITH_DOCUMENTS).where(MatchResult.user_id == user_id)
        if resume_id is not None:
            query = query.where(MatchResult.resume_id == resume_id)
        if job_id is not None:
            query = query.where(MatchResult.job_description_id == job_id)
        result = await self._session.scalars(query.order_by(MatchResult.overall_score.desc(), MatchResult.updated_at.desc()))
        return list(result)

    async def get_match(self, user_id: uuid.UUID, match_id: uuid.UUID) -> MatchResult:
        match = await self._session.scalar(
            select(MatchResult)
            .options(*_WITH_DOCUMENTS)
            .where(MatchResult.id == match_id, MatchResult.user_id == user_id)
            .execution_options(populate_existing=True)
        )
        if match is None:
            raise NotFoundError("Match not found.")
        return match

    async def delete_match(self, user_id: uuid.UUID, match_id: uuid.UUID) -> None:
        match = await self.get_match(user_id, match_id)
        await self._session.delete(match)
        await self._session.commit()
        logger.info("Match %s deleted", match_id)


def _parsed[T: (ResumeData, JobDescriptionData)](document: Resume | JobDescription, schema: type[T], label: str) -> T:
    """The document's structured data, or a 409 explaining why it cannot be matched yet."""
    if document.status != ParseStatus.PARSED or document.parsed_data is None:
        hint = {
            ParseStatus.PENDING: "it is waiting to be analyzed",
            ParseStatus.PROCESSING: "it is still being analyzed",
            ParseStatus.FAILED: "its analysis failed; re-run the analysis first",
        }.get(ParseStatus(document.status), "it has not been analyzed")
        raise ConflictError(f"The {label} cannot be matched yet: {hint}.")
    try:
        return schema.model_validate(document.parsed_data)
    except ValidationError as exc:  # stored data from an older schema version
        raise ConflictError(f"The {label}'s analysis is outdated; re-run the analysis.") from exc
