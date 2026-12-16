import uuid
from typing import Any

from sqlalchemy import ForeignKey, String, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin
from app.db.models.job_description import JobDescription
from app.db.models.resume import Resume


class MatchResult(TimestampMixin, Base):
    """The latest match analysis of one resume against one job description.

    Recomputing a match updates this row (one row per resume/job pair). The full,
    explainable result lives in `result`, validated by app.schemas.match.MatchResultData;
    `overall_score` is duplicated as a column so matches can be sorted/filtered in SQL.
    Deleting the resume or the job description deletes its matches (ON DELETE CASCADE).
    """

    __tablename__ = "match_results"
    __table_args__ = (
        # Also serves lookups by resume_id (leading column), so no separate index for it.
        UniqueConstraint("resume_id", "job_description_id", name="uq_match_results_resume_id_job_description_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    resume_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("resumes.id", ondelete="CASCADE"))
    job_description_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("job_descriptions.id", ondelete="CASCADE"), index=True
    )

    overall_score: Mapped[int]
    result: Mapped[dict[str, Any]] = mapped_column(JSONB)
    # Embedding model used for semantic similarity (None if it was unavailable). Scores from
    # different embedding models are not comparable, so this is recorded with every result.
    embedding_model: Mapped[str | None] = mapped_column(String(200))

    # lazy="raise": async code must load these explicitly (joinedload) instead of
    # triggering hidden lazy-load queries, which fail under asyncio.
    resume: Mapped[Resume] = relationship(lazy="raise")
    job_description: Mapped[JobDescription] = relationship(lazy="raise")

    @property
    def rating(self) -> str:
        return self.result.get("rating", "")

    @property
    def resume_filename(self) -> str:
        return self.resume.original_filename

    @property
    def job_title(self) -> str | None:
        return self.job_description.job_title

    @property
    def company_name(self) -> str | None:
        return self.job_description.company_name

    @property
    def is_stale(self) -> bool:
        """True if the resume or job description changed after this match was computed."""
        return self.resume.updated_at > self.updated_at or self.job_description.updated_at > self.updated_at
