"""Resume business logic: upload processing, persistence and the AI parsing workflow."""

import asyncio
import hashlib
import logging
import uuid
from pathlib import PurePath

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.exceptions import (
    ConflictError,
    InvalidInputError,
    NotFoundError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
)
from app.db.base import ParseStatus
from app.db.models.resume import Resume
from app.schemas.resume import ResumeData
from app.services.parsing import (
    apply_user_correction,
    is_actively_processing,
    mark_pending,
    run_background_parse,
)
from app.services.pdf.extractor import extract_pdf_text
from app.services.resume.parser import ResumeParser

logger = logging.getLogger(__name__)

ALLOWED_CONTENT_TYPES = {"application/pdf", "application/x-pdf", "application/octet-stream"}


class ResumeService:
    def __init__(self, session: AsyncSession, settings: Settings) -> None:
        self._session = session
        self._settings = settings

    @property
    def max_upload_bytes(self) -> int:
        return self._settings.resume_max_file_size_mb * 1024 * 1024

    async def create_from_upload(
        self,
        user_id: uuid.UUID,
        filename: str | None,
        content_type: str | None,
        data: bytes,
    ) -> Resume:
        """Validate an uploaded PDF, extract its text and store a new resume (status: pending)."""
        safe_name = PurePath(filename or "").name[:255]  # drop any client-supplied directory parts
        if not safe_name.lower().endswith(".pdf"):
            raise UnsupportedMediaTypeError("Only PDF files (.pdf) are supported.")
        if content_type and content_type.split(";")[0].strip().lower() not in ALLOWED_CONTENT_TYPES:
            raise UnsupportedMediaTypeError("Only PDF files are supported.")
        if not data:
            raise InvalidInputError("The uploaded file is empty.")
        if len(data) > self.max_upload_bytes:
            raise PayloadTooLargeError(f"The file exceeds the {self._settings.resume_max_file_size_mb} MB limit.")

        # PyMuPDF is CPU-bound and synchronous: run it in a worker thread.
        extracted = await asyncio.to_thread(extract_pdf_text, data, self._settings.resume_max_pages)
        file_hash = hashlib.sha256(data).hexdigest()

        existing = await self._session.scalar(
            select(Resume.id).where(Resume.user_id == user_id, Resume.file_hash == file_hash)
        )
        if existing is not None:
            raise ConflictError(f"This resume has already been uploaded (resume id: {existing}).")

        resume = Resume(
            user_id=user_id,
            original_filename=safe_name,
            file_hash=file_hash,
            file_size_bytes=len(data),
            page_count=extracted.page_count,
            extracted_text=extracted.text,
            status=ParseStatus.PENDING,
        )
        self._session.add(resume)
        try:
            await self._session.commit()
        except IntegrityError as exc:  # two identical uploads at the same moment
            await self._session.rollback()
            raise ConflictError("This resume has already been uploaded.") from exc

        logger.info(
            "Resume %s stored (%d pages, %d chars of text)", resume.id, resume.page_count, len(resume.extracted_text)
        )
        return resume

    async def list_resumes(self, user_id: uuid.UUID) -> list[Resume]:
        result = await self._session.scalars(
            select(Resume).where(Resume.user_id == user_id).order_by(Resume.created_at.desc())
        )
        return list(result)

    async def get_resume(self, user_id: uuid.UUID, resume_id: uuid.UUID) -> Resume:
        # Filtering by user_id means one user can never read another user's resume.
        resume = await self._session.scalar(
            select(Resume).where(Resume.id == resume_id, Resume.user_id == user_id)
        )
        if resume is None:
            raise NotFoundError("Resume not found.")
        return resume

    async def update_parsed_data(self, user_id: uuid.UUID, resume_id: uuid.UUID, data: ResumeData) -> Resume:
        """Save user corrections to the structured resume data."""
        resume = await self.get_resume(user_id, resume_id)
        if is_actively_processing(resume):
            raise ConflictError("The resume is being analyzed. Try again when parsing has finished.")

        apply_user_correction(resume, data)
        await self._session.commit()
        logger.info("Resume %s corrected by user", resume.id)
        return resume

    async def request_parsing(self, user_id: uuid.UUID, resume_id: uuid.UUID) -> Resume:
        """Queue a (re-)parse. Overwrites earlier AI results and user corrections."""
        resume = await self.get_resume(user_id, resume_id)
        if is_actively_processing(resume):
            raise ConflictError("The resume is already being analyzed.")

        mark_pending(resume)
        await self._session.commit()
        return resume

    async def delete_resume(self, user_id: uuid.UUID, resume_id: uuid.UUID) -> None:
        resume = await self.get_resume(user_id, resume_id)
        await self._session.delete(resume)
        await self._session.commit()
        logger.info("Resume %s deleted", resume_id)


async def run_resume_parsing(
    resume_id: uuid.UUID,
    session_factory: async_sessionmaker[AsyncSession],
    parser: ResumeParser,
) -> None:
    """Background job: parse one resume with the LLM and store the result."""
    await run_background_parse(Resume, resume_id, session_factory, lambda r: parser.parse(r.extracted_text))
