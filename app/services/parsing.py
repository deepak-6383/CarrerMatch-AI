"""Shared workflow for documents that the LLM parses in the background.

Used by resumes and job descriptions: both store text first, respond to the client
immediately, and fill `parsed_data` later. Every outcome is recorded on the row's
`status`, so the frontend can poll for progress.
"""

import logging
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Protocol

from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.base import ParseStatus, ParsedDocumentMixin
from app.services.llm.exceptions import (
    LLMError,
    LLMModelNotFoundError,
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
)

logger = logging.getLogger(__name__)

# A parse still marked "processing" after this long was interrupted (e.g. server restart).
STALE_PROCESSING_AFTER = timedelta(minutes=10)

# Stored on the row and shown to the user, so these must not contain internal details.
PARSE_FAILURE_MESSAGES: dict[type[LLMError], str] = {
    LLMUnavailableError: "The AI model service was unavailable. Make sure Ollama is running, then retry.",
    LLMModelNotFoundError: "The configured AI model is not installed in Ollama.",
    LLMTimeoutError: "The AI model took too long to respond. Please retry.",
    LLMResponseError: "The AI model returned an unusable result. Please retry.",
}


class ParsedDocument(Protocol):
    """What the workflow needs from a model: the ParsedDocumentMixin columns plus timestamps."""

    id: uuid.UUID
    status: str
    error_message: str | None
    parsed_data: dict | None
    is_user_edited: bool
    parsed_at: datetime | None
    updated_at: datetime


def is_actively_processing(document: ParsedDocument) -> bool:
    return (
        document.status == ParseStatus.PROCESSING
        and datetime.now(UTC) - document.updated_at < STALE_PROCESSING_AFTER
    )


def mark_pending(document: ParsedDocument) -> None:
    document.status = ParseStatus.PENDING
    document.error_message = None


def apply_user_correction(document: ParsedDocument, data: BaseModel) -> None:
    document.parsed_data = data.model_dump(mode="json")
    document.is_user_edited = True
    document.status = ParseStatus.PARSED
    document.error_message = None


async def run_background_parse[D: ParsedDocumentMixin](
    model: type[D],
    document_id: uuid.UUID,
    session_factory: async_sessionmaker[AsyncSession],
    parse: Callable[[D], Awaitable[BaseModel]],
) -> None:
    """Load a document, run `parse` on it, and store the result or the failure.

    Runs after the HTTP response is sent, so it opens its own DB session.
    It never raises: background tasks have no caller to report errors to.
    """
    label = model.__name__
    async with session_factory() as session:
        document = await session.get(model, document_id)
        if document is None:
            logger.warning("%s %s disappeared before parsing", label, document_id)
            return

        document.status = ParseStatus.PROCESSING
        await session.commit()

        try:
            data = await parse(document)
        except LLMError as exc:
            document.status = ParseStatus.FAILED
            document.error_message = PARSE_FAILURE_MESSAGES.get(type(exc), "AI parsing failed. Please retry.")
            await session.commit()
            logger.warning("Parsing %s %s failed: %s", label, document_id, exc)
            return
        except Exception:
            # Never leave the document stuck in "processing".
            logger.exception("Unexpected error while parsing %s %s", label, document_id)
            await session.rollback()  # the session may be in a failed state
            document.status = ParseStatus.FAILED
            document.error_message = "Unexpected error during AI parsing. Please retry."
            await session.commit()
            return

        document.parsed_data = data.model_dump(mode="json")
        document.is_user_edited = False
        document.status = ParseStatus.PARSED
        document.parsed_at = datetime.now(UTC)
        await session.commit()
        logger.info("%s %s parsed successfully", label, document_id)
