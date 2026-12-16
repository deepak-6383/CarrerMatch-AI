"""Matching with REAL embeddings from Ollama (nomic-embed-text). Checks the calibrated thresholds.

Run with:  python -m pytest -m integration tests/integration/test_matching_live.py
"""

from datetime import date

import pytest

from app.core.config import get_settings
from app.schemas.job_description import JobDescriptionData
from app.schemas.resume import ResumeData
from app.services.llm.exceptions import LLMError
from app.services.llm.ollama_client import OllamaClient
from app.services.matching.engine import compute_match, semantic_texts
from app.services.matching.semantic import build_semantic_index
from tests.factories import SAMPLE_JOB_DATA, SAMPLE_JOB_DESCRIPTION, SAMPLE_RESUME_DATA, SAMPLE_RESUME_TEXT

pytestmark = pytest.mark.integration


async def test_sample_match_with_real_embeddings() -> None:
    settings = get_settings()
    client = OllamaClient(
        settings.ollama_base_url,
        settings.ollama_model,
        settings.ollama_request_timeout_seconds,
        settings.ollama_connect_timeout_seconds,
        embedding_model=settings.ollama_embedding_model,
    )
    try:
        await client.embed(["ping"])
    except LLMError as exc:
        pytest.skip(f"Embedding model not available: {exc}")

    resume = ResumeData.model_validate(SAMPLE_RESUME_DATA)
    job = JobDescriptionData.model_validate(SAMPLE_JOB_DATA)
    queries, documents = semantic_texts(resume, job)
    semantic, warning = await build_semantic_index(
        client,
        queries,
        documents,
        query_prefix=settings.embedding_query_prefix,
        document_prefix=settings.embedding_document_prefix,
    )
    assert warning is None and semantic.available

    result = compute_match(
        resume, SAMPLE_RESUME_TEXT, job, SAMPLE_JOB_DESCRIPTION, semantic, today=date(2026, 12, 17)
    )
    by_requirement = {r.requirement: r for r in result.responsibilities}

    # The REST API responsibility is clearly backed by the FastAPI bullet point...
    api = by_requirement["Design, build and maintain scalable REST APIs using Python and FastAPI."]
    assert api.status == "supported", api
    assert api.evidence is not None and "REST APIs" in api.evidence
    # ...while nothing in the resume is about Kafka.
    assert by_requirement["Build event-driven services with Kafka."].status != "supported"

    # Semantic similarity must not turn missing skills into matches.
    assert {s.skill for s in result.missing_skills} >= {"Redis", "Kubernetes"}
    assert result.education.status == "met"
    assert result.experience.meets_requirement is True
    assert 55 <= result.overall_score <= 90, result.overall_score
