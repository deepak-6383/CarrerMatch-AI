import uuid
from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import (
    CheckConstraint,
    Computed,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, utc_now

# Vector size of the embedding model (nomic-embed-text = 768). Changing the embedding model
# to one with another size needs a migration that alters this column.
EMBEDDING_DIMENSIONS = 768


class DocumentChunk(Base):
    """One searchable piece of a resume or job description, with its embedding (RAG).

    `content` is copied verbatim from the document's original text, so every answer
    can cite exactly what the user wrote. Document text never changes after upload,
    so chunks never go stale; they are deleted with their document (ON DELETE CASCADE).
    """

    __tablename__ = "document_chunks"
    __table_args__ = (
        # Exactly one source document per chunk.
        CheckConstraint("(resume_id IS NULL) <> (job_description_id IS NULL)", name="one_source"),
        # Stops a document being indexed twice by concurrent requests. NULLs never conflict
        # in PostgreSQL, so each constraint only applies to its own kind of document.
        UniqueConstraint("resume_id", "embedding_model", "chunk_index", name="uq_document_chunks_resume_chunk"),
        UniqueConstraint(
            "job_description_id", "embedding_model", "chunk_index", name="uq_document_chunks_job_description_chunk"
        ),
        Index("ix_document_chunks_search_vector", "search_vector", postgresql_using="gin"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    resume_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("resumes.id", ondelete="CASCADE"))
    job_description_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("job_descriptions.id", ondelete="CASCADE")
    )

    chunk_index: Mapped[int] = mapped_column(Integer)
    section: Mapped[str | None] = mapped_column(String(100))
    content: Mapped[str] = mapped_column(Text)
    # Vectors from different models are not comparable, so search only uses the current model's.
    embedding_model: Mapped[str] = mapped_column(String(200))
    embedding: Mapped[list[float]] = mapped_column(VECTOR(EMBEDDING_DIMENSIONS))
    # Keyword-search form of the chunk (section name + text), maintained by PostgreSQL itself.
    # Used next to vector search: embeddings capture meaning, keywords catch exact terms.
    search_vector: Mapped[Any] = mapped_column(
        TSVECTOR, Computed("to_tsvector('english', coalesce(section, '') || ' ' || content)", persisted=True)
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, server_default=func.now()
    )
