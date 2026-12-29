import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin

if TYPE_CHECKING:
    from app.db.models.job_description import JobDescription
    from app.db.models.resume import Resume


class InterviewSession(TimestampMixin, Base):
    """A mock interview for one resume, optionally aimed at one job (SOW Module 9).

    Questions are generated in the background: status goes generating -> ready (or failed).
    Deleting the resume or the job deletes its sessions (ON DELETE CASCADE).
    """

    __tablename__ = "interview_sessions"
    __table_args__ = (CheckConstraint("status IN ('generating', 'ready', 'failed')", name="status_valid"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    resume_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("resumes.id", ondelete="CASCADE"), index=True)
    job_description_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("job_descriptions.id", ondelete="CASCADE"), index=True
    )
    status: Mapped[str] = mapped_column(String(20))
    error_message: Mapped[str | None] = mapped_column(String(500))
    requested_count: Mapped[int] = mapped_column(Integer)
    skill_gaps: Mapped[list[str]] = mapped_column(JSONB, default=list)
    warnings: Mapped[list[str]] = mapped_column(JSONB, default=list)
    model: Mapped[str | None] = mapped_column(String(200))  # LLM that wrote the questions

    resume: Mapped["Resume"] = relationship(lazy="raise")
    job_description: Mapped["JobDescription | None"] = relationship(lazy="raise")
    questions: Mapped[list["InterviewQuestion"]] = relationship(
        lazy="raise", order_by="InterviewQuestion.position", cascade="all, delete-orphan", passive_deletes=True
    )


class InterviewQuestion(TimestampMixin, Base):
    """One question of a mock interview, with the user's latest answer and its evaluation.

    `evaluation` is validated by app.schemas.interview.AnswerEvaluation.
    """

    __tablename__ = "interview_questions"
    __table_args__ = (UniqueConstraint("session_id", "position", name="uq_interview_questions_session_id_position"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    # No separate index: the unique (session_id, position) index serves lookups by session_id.
    session_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("interview_sessions.id", ondelete="CASCADE"))
    position: Mapped[int] = mapped_column(Integer)
    category: Mapped[str] = mapped_column(String(20))
    question: Mapped[str] = mapped_column(Text)
    focus: Mapped[str] = mapped_column(String(200))
    resume_evidence: Mapped[str | None] = mapped_column(Text)
    suggested_answer: Mapped[str | None] = mapped_column(Text)
    criteria: Mapped[list[str]] = mapped_column(JSONB)
    answer: Mapped[str | None] = mapped_column(Text)
    evaluation: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    answered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
