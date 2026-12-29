import uuid
from typing import TYPE_CHECKING, Any

from sqlalchemy import ForeignKey, Integer, String
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin

if TYPE_CHECKING:
    from app.db.models.resume import Resume


class ResumeAnalysis(TimestampMixin, Base):
    """The latest quality analysis of a resume (SOW Module 2). One per resume; re-analyzing replaces it.

    `result` is validated by app.schemas.resume_analysis.ResumeAnalysisData.
    """

    __tablename__ = "resume_analyses"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    resume_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("resumes.id", ondelete="CASCADE"), unique=True)
    overall_score: Mapped[int] = mapped_column(Integer)
    result: Mapped[dict[str, Any]] = mapped_column(JSONB)
    model: Mapped[str | None] = mapped_column(String(200))  # LLM that wrote the suggestions

    resume: Mapped["Resume"] = relationship(lazy="raise")

    @property
    def is_stale(self) -> bool:
        """True if the resume (e.g. its extracted data) changed after this analysis."""
        return self.resume.updated_at > self.updated_at
