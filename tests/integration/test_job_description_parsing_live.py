"""Live test: real Qwen3 analysis of a job description (no database). Takes ~30-90 s.

Run with:  python -m pytest -m integration
"""

from collections.abc import AsyncIterator

import pytest

from app.core.config import get_settings
from app.services.job_description.parser import JobDescriptionParser
from app.services.llm.ollama_client import OllamaClient
from tests.factories import SAMPLE_JOB_DESCRIPTION

pytestmark = pytest.mark.integration


@pytest.fixture
async def parser() -> AsyncIterator[JobDescriptionParser]:
    settings = get_settings()
    llm = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        request_timeout=settings.ollama_request_timeout_seconds,
        connect_timeout=settings.ollama_connect_timeout_seconds,
    )
    yield JobDescriptionParser(llm, max_chars=settings.job_description_llm_max_chars, num_ctx=settings.ollama_num_ctx)
    await llm.aclose()


async def test_qwen3_analyzes_sample_job_description(parser: JobDescriptionParser) -> None:
    data = await parser.parse(SAMPLE_JOB_DESCRIPTION)

    assert data.job_title and "Backend Engineer" in data.job_title
    assert data.company_name == "Nimbus Fintech"
    assert (data.experience.min_years, data.experience.max_years) == (4, 6)

    mandatory = {s.lower() for s in data.mandatory_skills}
    preferred = {s.lower() for s in data.preferred_skills}
    assert {"python", "fastapi", "postgresql", "redis", "docker"} <= mandatory
    assert {"kubernetes", "aws"} <= preferred
    assert not mandatory & {"kubernetes", "aws"}, "nice-to-have skills must not be mandatory"

    assert all(len(s.split()) <= 4 for s in data.mandatory_skills + data.preferred_skills)
    assert data.location and "Bengaluru" in data.location
    assert data.education_requirements
    assert len(data.responsibilities) >= 3
