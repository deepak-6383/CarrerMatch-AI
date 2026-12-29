"""Job Application Tracker business logic (SOW Module 8).

Used by both the REST API and the MCP tools, so the rules (ownership, allowed status
changes, history) live in one place.
"""

import logging
import uuid
from datetime import date

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.exceptions import ConflictError, InvalidInputError, NotFoundError
from app.db.models.job_application import (
    ALLOWED_TRANSITIONS,
    ApplicationStatus,
    ApplicationStatusEvent,
    JobApplication,
)
from app.db.models.job_description import JobDescription
from app.db.models.resume import Resume
from app.schemas.application import ApplicationCreate, ApplicationUpdate

logger = logging.getLogger(__name__)

# Statuses that mean the user has actually applied (so an application date makes sense).
_APPLIED_OR_LATER = {
    ApplicationStatus.APPLIED,
    ApplicationStatus.INTERVIEWING,
    ApplicationStatus.OFFER,
    ApplicationStatus.ACCEPTED,
    ApplicationStatus.REJECTED,
}


class ApplicationService:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, user_id: uuid.UUID, payload: ApplicationCreate) -> JobApplication:
        company, title = payload.company_name, payload.job_title
        if payload.job_description_id is not None:
            job = await self._owned_job(user_id, payload.job_description_id)
            existing = await self._session.scalar(
                select(JobApplication.id).where(
                    JobApplication.user_id == user_id, JobApplication.job_description_id == job.id
                )
            )
            if existing is not None:
                raise ConflictError(f"An application for this job description already exists (id: {existing}).")
            company = company or job.company_name
            title = title or job.job_title
            if not (company and title):
                raise InvalidInputError(
                    "The job description has no analyzed company or job title yet. "
                    "Provide company_name and job_title."
                )
        if payload.resume_id is not None:
            await self._check_resume(user_id, payload.resume_id)
        assert company and title  # guaranteed by the schema or the checks above

        applied_on = payload.applied_on
        if applied_on is None and payload.status in _APPLIED_OR_LATER:
            applied_on = date.today()

        application = JobApplication(
            user_id=user_id,
            job_description_id=payload.job_description_id,
            resume_id=payload.resume_id,
            company_name=company[:200],
            job_title=title[:200],
            status=payload.status,
            applied_on=applied_on,
            follow_up_on=payload.follow_up_on,
            job_url=str(payload.job_url) if payload.job_url else None,
            notes=payload.notes,
            events=[ApplicationStatusEvent(from_status=None, to_status=payload.status, note="Application created")],
        )
        self._session.add(application)
        try:
            await self._session.commit()
        except IntegrityError as exc:  # the same job added twice at the same moment
            await self._session.rollback()
            raise ConflictError("An application for this job description already exists.") from exc

        logger.info("Application %s created (status=%s)", application.id, application.status)
        return application

    async def list_applications(
        self, user_id: uuid.UUID, status: ApplicationStatus | None = None
    ) -> list[JobApplication]:
        query = select(JobApplication).where(JobApplication.user_id == user_id)
        if status is not None:
            query = query.where(JobApplication.status == status)
        result = await self._session.scalars(query.order_by(JobApplication.updated_at.desc()))
        return list(result)

    async def get_application(
        self, user_id: uuid.UUID, application_id: uuid.UUID, *, for_update: bool = False
    ) -> JobApplication:
        """Load one of the user's applications with its status history (404 for anyone else's)."""
        query = (
            select(JobApplication)
            .where(JobApplication.id == application_id, JobApplication.user_id == user_id)
            .options(selectinload(JobApplication.events))
        )
        if for_update:
            # Row lock: two status changes at the same moment are applied one after the other.
            query = query.with_for_update(of=JobApplication)
        application = await self._session.scalar(query)
        if application is None:
            raise NotFoundError("Application not found.")
        return application

    async def update(
        self, user_id: uuid.UUID, application_id: uuid.UUID, payload: ApplicationUpdate
    ) -> JobApplication:
        application = await self.get_application(user_id, application_id)
        changes = payload.model_dump(exclude_unset=True)
        if changes.get("resume_id") is not None:
            await self._check_resume(user_id, changes["resume_id"])
        if "job_url" in changes:
            changes["job_url"] = str(payload.job_url) if payload.job_url else None
        for field, value in changes.items():
            setattr(application, field, value)
        await self._session.commit()
        logger.info("Application %s updated (%s)", application.id, ", ".join(sorted(changes)))
        return application

    async def change_status(
        self, user_id: uuid.UUID, application_id: uuid.UUID, new_status: ApplicationStatus, note: str | None = None
    ) -> JobApplication:
        application = await self.get_application(user_id, application_id, for_update=True)
        current = ApplicationStatus(application.status)
        if new_status == current:
            await self._session.rollback()  # release the row lock
            raise ConflictError(f"The application is already '{current}'.")
        if new_status not in ALLOWED_TRANSITIONS[current]:
            # Built before the rollback: a rollback expires loaded objects.
            allowed = ", ".join(application.allowed_next_statuses) or "none (this is a final status)"
            await self._session.rollback()
            raise ConflictError(f"Cannot change status from '{current}' to '{new_status}'. Allowed: {allowed}.")

        application.status = new_status
        if application.applied_on is None and new_status in _APPLIED_OR_LATER:
            application.applied_on = date.today()
        application.events.append(ApplicationStatusEvent(from_status=current, to_status=new_status, note=note))
        await self._session.commit()
        logger.info("Application %s status %s -> %s", application.id, current, new_status)
        return application

    async def delete(self, user_id: uuid.UUID, application_id: uuid.UUID) -> None:
        application = await self.get_application(user_id, application_id)
        await self._session.delete(application)
        await self._session.commit()
        logger.info("Application %s deleted", application_id)

    async def _owned_job(self, user_id: uuid.UUID, job_id: uuid.UUID) -> JobDescription:
        job = await self._session.scalar(
            select(JobDescription).where(JobDescription.id == job_id, JobDescription.user_id == user_id)
        )
        if job is None:
            raise NotFoundError("Job description not found.")
        return job

    async def _check_resume(self, user_id: uuid.UUID, resume_id: uuid.UUID) -> None:
        found = await self._session.scalar(
            select(Resume.id).where(Resume.id == resume_id, Resume.user_id == user_id)
        )
        if found is None:
            raise NotFoundError("Resume not found.")
