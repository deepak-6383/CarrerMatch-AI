import pytest

from app.core.exceptions import InvalidInputError, UnsupportedMediaTypeError
from app.services.pdf.extractor import extract_pdf_text
from app.services.text_utils import clean_text
from tests.factories import make_pdf


def test_extracts_text_from_valid_pdf() -> None:
    result = extract_pdf_text(make_pdf(), max_pages=10)

    assert result.page_count == 1
    assert "Priya Sharma" in result.text
    assert "priya.sharma.dev@example.com" in result.text
    assert "FastAPI" in result.text


def test_rejects_non_pdf_bytes() -> None:
    with pytest.raises(UnsupportedMediaTypeError):
        extract_pdf_text(b"PK\x03\x04 this is a zip/docx file", max_pages=10)


def test_rejects_corrupted_pdf() -> None:
    with pytest.raises(InvalidInputError, match="corrupted"):
        extract_pdf_text(b"%PDF-1.7\n this is not really a pdf", max_pages=10)


def test_rejects_password_protected_pdf() -> None:
    with pytest.raises(InvalidInputError, match="Password-protected"):
        extract_pdf_text(make_pdf(password="secret"), max_pages=10)


def test_rejects_too_many_pages() -> None:
    with pytest.raises(InvalidInputError, match="maximum is 2"):
        extract_pdf_text(make_pdf(pages=3), max_pages=2)


def test_rejects_pdf_without_text() -> None:
    # A blank page behaves like a scanned (image-only) resume: no extractable text.
    with pytest.raises(InvalidInputError, match="No readable text"):
        extract_pdf_text(make_pdf(text=""), max_pages=10)


def test_clean_text_normalizes_pdf_artifacts() -> None:
    raw = "Proﬁcient   in\tPython\x00\n\n\n\n  Team player  "
    assert clean_text(raw) == "Proficient in Python\n\nTeam player"
