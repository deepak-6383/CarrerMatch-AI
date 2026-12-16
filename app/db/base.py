"""Declarative base class and shared column mixins for all ORM models."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import DateTime, MetaData, String, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Deterministic constraint names, so Alembic can reliably alter/drop them later
# (otherwise PostgreSQL generates names that autogenerate cannot track).
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


def utc_now() -> datetime:
    return datetime.now(UTC)


class TimestampMixin:
    """created_at / updated_at columns.

    Values are set in Python (not only by the database) so they are available on the
    object right after a flush; in async code, re-loading an expired attribute would
    otherwise need an extra awaited query.
    """

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, server_default=func.now()
    )


class ParseStatus(StrEnum):
    """Lifecycle of a document that the LLM turns into structured data."""

    PENDING = "pending"  # text stored, AI parsing queued
    PROCESSING = "processing"  # AI parsing running
    PARSED = "parsed"  # structured data available
    FAILED = "failed"  # AI parsing failed; can be retried


# Used in each table's CHECK constraint, so the database rejects any other value.
PARSE_STATUS_CHECK = "status IN ('pending', 'processing', 'parsed', 'failed')"


class ParsedDocumentMixin:
    """Columns for documents analyzed by the LLM in the background (resumes, job descriptions)."""

    # Stored as text + CHECK constraint instead of a PostgreSQL ENUM type:
    # adding a status later is a one-line migration instead of an ALTER TYPE.
    status: Mapped[str] = mapped_column(String(20), default=ParseStatus.PENDING)
    error_message: Mapped[str | None] = mapped_column(String(500))
    # Structured result, validated by the matching Pydantic schema before it is saved.
    parsed_data: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    is_user_edited: Mapped[bool] = mapped_column(default=False)
    parsed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
