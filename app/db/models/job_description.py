import uuid

from sqlalchemy import CheckConstraint, ForeignKey, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import PARSE_STATUS_CHECK, Base, ParsedDocumentMixin, TimestampMixin


class JobDescription(ParsedDocumentMixin, TimestampMixin, Base):
    """A job description pasted by the user and analyzed by the LLM.

    The extracted requirements (skills, experience, education, ...) live in `parsed_data`,
    validated by app.schemas.job_description.JobDescriptionData.
    """

    __tablename__ = "job_descriptions"
    __table_args__ = (
        UniqueConstraint("user_id", "text_hash", name="uq_job_descriptions_user_id_text_hash"),
        CheckConstraint(PARSE_STATUS_CHECK, name="status_valid"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    # No separate index: the unique (user_id, text_hash) index already serves lookups by user_id.
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))

    raw_text: Mapped[str] = mapped_column(Text)
    # SHA-256 of the cleaned text, to detect the same job description pasted twice.
    text_hash: Mapped[str] = mapped_column(String(64))
    source_url: Mapped[str | None] = mapped_column(String(2000))

    @property
    def job_title(self) -> str | None:
        return (self.parsed_data or {}).get("job_title")

    @property
    def company_name(self) -> str | None:
        return (self.parsed_data or {}).get("company_name")
