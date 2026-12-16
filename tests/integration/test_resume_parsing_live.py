"""Live test: real PDF extraction + real Qwen3 parsing (no database). Takes ~30-90 s.

Run with:  python -m pytest -m integration
"""

from collections.abc import AsyncIterator

import pytest

from app.core.config import get_settings
from app.services.llm.ollama_client import OllamaClient
from app.services.pdf.extractor import extract_pdf_text
from app.services.resume.parser import ResumeParser
from tests.factories import make_pdf

pytestmark = pytest.mark.integration


@pytest.fixture
async def parser() -> AsyncIterator[ResumeParser]:
    settings = get_settings()
    llm = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        request_timeout=settings.ollama_request_timeout_seconds,
        connect_timeout=settings.ollama_connect_timeout_seconds,
    )
    yield ResumeParser(llm, max_chars=settings.resume_llm_max_chars, num_ctx=settings.ollama_num_ctx)
    await llm.aclose()


async def test_qwen3_parses_sample_resume(parser: ResumeParser) -> None:
    text = extract_pdf_text(make_pdf(), max_pages=10).text

    data = await parser.parse(text)

    assert data.contact.full_name and "Priya" in data.contact.full_name
    assert data.contact.email == "priya.sharma.dev@example.com"
    technical = {s.lower() for s in data.skills.technical}
    assert {"python", "fastapi", "postgresql"} <= technical
    assert len(data.experience) >= 2
    acme = next(e for e in data.experience if "Acme" in (e.company or ""))
    assert acme.job_title and "Software Engineer" in acme.job_title
    assert acme.highlights, "bullet points should be extracted"
    assert data.education and "Vellore" in (data.education[0].institution or "")
    assert data.education[0].degree and "B.Tech" in data.education[0].degree
    assert data.projects and "Django" in data.projects[0].technologies
