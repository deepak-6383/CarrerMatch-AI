import uuid
from datetime import date, datetime
from enum import StrEnum

from sqlalchemy import CheckConstraint, Date, DateTime, ForeignKey, Index, String, Text, func, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, utc_now


class ApplicationStatus(StrEnum):
    """Where a job application stands in the hiring process."""

    SAVED = "saved"  # interesting job, not applied yet
    APPLIED = "applied"
    INTERVIEWING = "interviewing"
    OFFER = "offer"
    ACCEPTED = "accepted"  # final
    REJECTED = "rejected"  # final
    WITHDRAWN = "withdrawn"  # final: the user stopped (including declining an offer)


# The allowed status changes. Anything else (e.g. "offer" back to "saved") is rejected,
# so the status history stays a believable timeline for the dashboard.
ALLOWED_TRANSITIONS: dict[ApplicationStatus, frozenset[ApplicationStatus]] = {
    ApplicationStatus.SAVED: frozenset({ApplicationStatus.APPLIED, ApplicationStatus.WITHDRAWN}),
    ApplicationStatus.APPLIED: frozenset(
        {ApplicationStatus.INTERVIEWING, ApplicationStatus.OFFER, ApplicationStatus.REJECTED, ApplicationStatus.WITHDRAWN}
    ),
    ApplicationStatus.INTERVIEWING: frozenset(
        {ApplicationStatus.OFFER, ApplicationStatus.REJECTED, ApplicationStatus.WITHDRAWN}
    ),
    ApplicationStatus.OFFER: frozenset(
        {ApplicationStatus.ACCEPTED, ApplicationStatus.REJECTED, ApplicationStatus.WITHDRAWN}
    ),
    ApplicationStatus.ACCEPTED: frozenset(),
    ApplicationStatus.REJECTED: frozenset(),
    ApplicationStatus.WITHDRAWN: frozenset(),
}

_STATUS_VALUES = ", ".join(f"'{s.value}'" for s in ApplicationStatus)


class JobApplication(TimestampMixin, Base):
    """A job the user is applying to, tracked through the hiring process (SOW Module 8).

    Company and job title are stored on the application itself (copied from the analyzed job
    description, or typed by the user), so the record stays meaningful if the job description
    or resume it was linked to is deleted later: those links are then set to NULL.
    """

    __tablename__ = "job_applications"
    __table_args__ = (
        CheckConstraint(f"status IN ({_STATUS_VALUES})", name="status_valid"),
        # One application per job description; applications without a linked JD are not limited.
        Index(
            "uq_job_applications_user_id_job_description_id",
            "user_id",
            "job_description_id",
            unique=True,
            postgresql_where=text("job_description_id IS NOT NULL"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    job_description_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("job_descriptions.id", ondelete="SET NULL")
    )
    resume_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("resumes.id", ondelete="SET NULL"))

    company_name: Mapped[str] = mapped_column(String(200))
    job_title: Mapped[str] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(20), default=ApplicationStatus.SAVED)
    applied_on: Mapped[date | None] = mapped_column(Date)
    follow_up_on: Mapped[date | None] = mapped_column(Date)
    job_url: Mapped[str | None] = mapped_column(String(2000))
    notes: Mapped[str | None] = mapped_column(Text)

    events: Mapped[list["ApplicationStatusEvent"]] = relationship(
        back_populates="application",
        order_by="ApplicationStatusEvent.created_at",
        lazy="raise",  # async: always load explicitly (selectinload) instead of a hidden query
        cascade="all, delete-orphan",
    )

    @property
    def allowed_next_statuses(self) -> list[ApplicationStatus]:
        allowed = ALLOWED_TRANSITIONS[ApplicationStatus(self.status)]
        return [s for s in ApplicationStatus if s in allowed]  # in workflow order


class ApplicationStatusEvent(Base):
    """One status change of an application: the history behind the current status."""

    __tablename__ = "application_status_events"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    application_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("job_applications.id", ondelete="CASCADE"), index=True
    )
    from_status: Mapped[str | None] = mapped_column(String(20))  # NULL for the initial status
    to_status: Mapped[str] = mapped_column(String(20))
    note: Mapped[str | None] = mapped_column(String(500))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, server_default=func.now()
    )

    application: Mapped[JobApplication] = relationship(back_populates="events")
