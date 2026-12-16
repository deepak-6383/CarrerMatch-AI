import uuid

from sqlalchemy import CheckConstraint, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import PARSE_STATUS_CHECK, Base, ParsedDocumentMixin, TimestampMixin


class Resume(ParsedDocumentMixin, TimestampMixin, Base):
    """An uploaded resume.

    The PDF file itself is NOT stored (SOW: avoid unnecessary storage of sensitive
    content). We keep the extracted text (needed for analysis and RAG) and a SHA-256
    hash of the file to detect duplicate uploads.
    `parsed_data` is validated by app.schemas.resume.ResumeData.
    """

    __tablename__ = "resumes"
    __table_args__ = (
        UniqueConstraint("user_id", "file_hash", name="uq_resumes_user_id_file_hash"),
        CheckConstraint(PARSE_STATUS_CHECK, name="status_valid"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    # No separate index: the unique (user_id, file_hash) index already serves lookups by user_id.
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))

    original_filename: Mapped[str] = mapped_column(String(255))
    file_hash: Mapped[str] = mapped_column(String(64))
    file_size_bytes: Mapped[int] = mapped_column(Integer)
    page_count: Mapped[int] = mapped_column(Integer)
    extracted_text: Mapped[str] = mapped_column(Text)
