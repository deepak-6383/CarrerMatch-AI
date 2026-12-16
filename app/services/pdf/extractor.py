"""Validate PDF bytes and extract clean text with PyMuPDF.

This module is synchronous and CPU-bound on purpose; callers run it in a worker
thread (asyncio.to_thread) so it never blocks the event loop.
"""

import logging
from dataclasses import dataclass

import pymupdf

from app.core.exceptions import InvalidInputError, UnsupportedMediaTypeError
from app.services.text_utils import clean_text

logger = logging.getLogger(__name__)

PDF_MAGIC = b"%PDF-"
# Below this many characters a "resume" is almost certainly a scanned image.
MIN_TEXT_CHARS = 100


@dataclass(frozen=True)
class ExtractedPdf:
    text: str
    page_count: int


def extract_pdf_text(data: bytes, max_pages: int) -> ExtractedPdf:
    """Validate the bytes as a usable, text-based PDF and return its cleaned text."""
    if not data.startswith(PDF_MAGIC):
        # The extension and Content-Type are client-controlled; the file signature is not.
        raise UnsupportedMediaTypeError("The file is not a valid PDF document.")

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except (pymupdf.FileDataError, pymupdf.EmptyFileError, RuntimeError) as exc:
        logger.info("PDF could not be opened: %s", exc)
        raise InvalidInputError("The PDF file is corrupted or cannot be read.") from exc

    with doc:
        if doc.needs_pass:
            raise InvalidInputError("Password-protected PDFs are not supported. Please upload an unlocked file.")
        if doc.page_count == 0:
            raise InvalidInputError("The PDF has no pages.")
        if doc.page_count > max_pages:
            raise InvalidInputError(f"The PDF has {doc.page_count} pages; the maximum is {max_pages}.")

        # sort=True orders text blocks top-to-bottom, left-to-right, which keeps
        # multi-column resume layouts in a sensible reading order.
        pages = [page.get_text("text", sort=True) for page in doc]
        page_count = doc.page_count

    text = clean_text("\n\n".join(pages))
    if len(text) < MIN_TEXT_CHARS:
        raise InvalidInputError(
            "No readable text was found. Scanned/image-only PDFs are not supported; "
            "please upload a PDF exported from a document editor."
        )
    return ExtractedPdf(text=text, page_count=page_count)
