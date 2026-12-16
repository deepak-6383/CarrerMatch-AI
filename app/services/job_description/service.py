"""Job description business logic: storage, user corrections and the AI analysis workflow."""

import hashlib
import logging
import uuid

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.exceptions import ConflictError, InvalidInputError, NotFoundError
from app.db.base import ParseStatus
from app.db.models.job_description import JobDescription
from app.schemas.job_description import JD_MIN_CHARS, JobDescriptionCreate, JobDescriptionData
from app.services.job_description.parser import JobDescriptionParser
from app.services.parsing import (
    apply_user_correction,
    is_actively_processing,
    mark_pending,
    run_background_parse,
)
from app.services.text_utils import clean_text

logger = logging.getLogger(__name__)


class JobDescriptionService:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, user_id: uuid.UUID, payload: JobDescriptionCreate) -> JobDescription:
        """Store a pasted job description (status: pending). AI analysis runs afterwards."""
        text = clean_text(payload.text)
        if len(text) < JD_MIN_CHARS:  # cleaning may remove whitespace/control characters
            raise InvalidInputError(f"The job description must contain at least {JD_MIN_CHARS} characters of text.")
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

        existing = await self._session.scalar(
            select(JobDescription.id).where(JobDescription.user_id == user_id, JobDescription.text_hash == text_hash)
        )
        if existing is not None:
            raise ConflictError(f"This job description has already been added (id: {existing}).")

        job = JobDescription(
            user_id=user_id,
            raw_text=text,
            text_hash=text_hash,
            source_url=str(payload.source_url) if payload.source_url else None,
            status=ParseStatus.PENDING,
        )
        self._session.add(job)
        try:
            await self._session.commit()
        except IntegrityError as exc:  # the same text submitted twice at the same moment
            await self._session.rollback()
            raise ConflictError("This job description has already been added.") from exc

        logger.info("Job description %s stored (%d chars)", job.id, len(text))
        return job

    async def list_job_descriptions(self, user_id: uuid.UUID) -> list[JobDescription]:
        result = await self._session.scalars(
            select(JobDescription)
            .where(JobDescription.user_id == user_id)
            .order_by(JobDescription.created_at.desc())
        )
        return list(result)

    async def get_job_description(self, user_id: uuid.UUID, job_id: uuid.UUID) -> JobDescription:
        job = await self._session.scalar(
            select(JobDescription).where(JobDescription.id == job_id, JobDescription.user_id == user_id)
        )
        if job is None:
            raise NotFoundError("Job description not found.")
        return job

    async def update_parsed_data(
        self, user_id: uuid.UUID, job_id: uuid.UUID, data: JobDescriptionData
    ) -> JobDescription:
        """Save the user's reviewed/corrected version of the extracted requirements."""
        job = await self.get_job_description(user_id, job_id)
        if is_actively_processing(job):
            raise ConflictError("The job description is being analyzed. Try again when analysis has finished.")

        apply_user_correction(job, data)
        await self._session.commit()
        logger.info("Job description %s corrected by user", job.id)
        return job

    async def request_parsing(self, user_id: uuid.UUID, job_id: uuid.UUID) -> JobDescription:
        """Queue a (re-)analysis. Overwrites earlier AI results and user corrections."""
        job = await self.get_job_description(user_id, job_id)
        if is_actively_processing(job):
            raise ConflictError("The job description is already being analyzed.")

        mark_pending(job)
        await self._session.commit()
        return job

    async def delete_job_description(self, user_id: uuid.UUID, job_id: uuid.UUID) -> None:
        job = await self.get_job_description(user_id, job_id)
        await self._session.delete(job)
        await self._session.commit()
        logger.info("Job description %s deleted", job_id)


async def run_job_description_parsing(
    job_id: uuid.UUID,
    session_factory: async_sessionmaker[AsyncSession],
    parser: JobDescriptionParser,
) -> None:
    """Background job: analyze one job description with the LLM and store the result."""
    await run_background_parse(JobDescription, job_id, session_factory, lambda j: parser.parse(j.raw_text))
