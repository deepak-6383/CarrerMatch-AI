"""Live test: the real Ollama model reviews the sample resume, and every suggestion is grounded.

Run with:  python -m pytest -m integration tests/integration/test_resume_analysis_live.py
"""

import re
from datetime import date

import pytest

from app.core.config import get_settings
from app.schemas.resume import ResumeData
from app.services.llm.exceptions import LLMUnavailableError
from app.services.llm.ollama_client import OllamaClient
from app.services.resume_analysis.checks import analyze_rules
from app.services.resume_analysis.reviewer import ResumeReviewer, unsupported_numbers
from tests.factories import SAMPLE_RESUME_DATA, SAMPLE_RESUME_TEXT

pytestmark = pytest.mark.integration


async def test_real_model_review_is_grounded() -> None:
    settings = get_settings()
    llm = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        request_timeout=settings.ollama_request_timeout_seconds,
        connect_timeout=settings.ollama_connect_timeout_seconds,
        embedding_model=settings.ollama_embedding_model,
    )
    data = ResumeData.model_validate(SAMPLE_RESUME_DATA)
    findings = analyze_rules(data, date.today())
    try:
        review, _ = await ResumeReviewer(llm, num_ctx=settings.ollama_num_ctx).review(data, SAMPLE_RESUME_TEXT, findings.bullet_issues)
    except LLMUnavailableError:
        pytest.skip("Ollama is not running")
    finally:
        await llm.aclose()

    assert review.suggested_summary, "the model should write a summary"
    assert review.strengths
    resume_bullets = {h for item in data.experience for h in item.highlights}
    for rewrite in review.bullet_rewrites:
        assert rewrite.original in resume_bullets
        assert not unsupported_numbers(rewrite.improved, SAMPLE_RESUME_TEXT)
    for text in [review.suggested_summary, *review.strengths]:
        assert not unsupported_numbers(text, SAMPLE_RESUME_TEXT)
        assert not re.search(r"\bI (am|have|built|developed|worked|led)\b", text), "should not be written with I"
