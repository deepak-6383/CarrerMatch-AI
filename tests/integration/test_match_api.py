"""End-to-end API tests for /matches against the real database, with fake embeddings.

Resumes and job descriptions are inserted already parsed, so no chat model is needed.
Run with:  python -m pytest -m integration
"""

import hashlib
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.base import ParseStatus
from app.db.models.job_description import JobDescription
from app.db.models.resume import Resume
from app.db.models.user import User
from app.services.llm.exceptions import LLMUnavailableError
from tests.factories import SAMPLE_JOB_DATA, SAMPLE_JOB_DESCRIPTION, SAMPLE_RESUME_DATA, SAMPLE_RESUME_TEXT
from tests.integration.helpers import FakeLLM, create_user, delete_user, run_db

pytestmark = pytest.mark.integration

URL = "/api/v1/matches"


def _insert_resume(user_id: uuid.UUID, status: ParseStatus = ParseStatus.PARSED) -> uuid.UUID:
    async def work(session: AsyncSession) -> uuid.UUID:
        resume = Resume(
            user_id=user_id,
            original_filename="priya_sharma.pdf",
            file_hash=hashlib.sha256(uuid.uuid4().bytes).hexdigest(),
            file_size_bytes=1000,
            page_count=1,
            extracted_text=SAMPLE_RESUME_TEXT,
            status=status,
            parsed_data=SAMPLE_RESUME_DATA if status == ParseStatus.PARSED else None,
        )
        session.add(resume)
        await session.commit()
        return resume.id

    return run_db(work)


def _insert_job(user_id: uuid.UUID) -> uuid.UUID:
    async def work(session: AsyncSession) -> uuid.UUID:
        job = JobDescription(
            user_id=user_id,
            raw_text=SAMPLE_JOB_DESCRIPTION,
            text_hash=hashlib.sha256(uuid.uuid4().bytes).hexdigest(),
            status=ParseStatus.PARSED,
            parsed_data=SAMPLE_JOB_DATA,
        )
        session.add(job)
        await session.commit()
        return job.id

    return run_db(work)


@pytest.fixture
def documents(test_user: User) -> tuple[uuid.UUID, uuid.UUID]:
    return _insert_resume(test_user.id), _insert_job(test_user.id)


def _create(client: TestClient, resume_id: uuid.UUID, job_id: uuid.UUID) -> dict:
    response = client.post(URL, json={"resume_id": str(resume_id), "job_description_id": str(job_id)})
    assert response.status_code == 200, response.text
    return response.json()


def test_create_match_returns_explained_score(client: TestClient, documents: tuple[uuid.UUID, uuid.UUID]) -> None:
    body = _create(client, *documents)

    assert body["resume_filename"] == "priya_sharma.pdf"
    assert body["job_title"] == "Senior Backend Engineer (Python)"
    assert body["company_name"] == "Nimbus Fintech"
    assert body["embedding_model"] == "fake-embed"
    assert body["is_stale"] is False
    result = body["result"]
    assert result["overall_score"] == body["overall_score"]
    assert 0 <= body["overall_score"] <= 100
    assert result["semantic_similarity_available"] is True
    assert [c["key"] for c in result["components"]] == ["skills", "experience", "semantic", "requirements"]
    assert {s["skill"] for s in result["missing_skills"]} >= {"Redis", "Kubernetes"}
    assert result["experience"]["meets_requirement"] is True
    assert any("Redis" in r["message"] for r in result["recommendations"])


def test_recompute_updates_the_same_match(client: TestClient, documents: tuple[uuid.UUID, uuid.UUID]) -> None:
    first = _create(client, *documents)
    second = _create(client, *documents)
    assert second["id"] == first["id"]
    assert second["updated_at"] >= first["updated_at"]
    assert len(client.get(URL).json()) == 1


def test_list_get_and_delete(client: TestClient, test_user: User, documents: tuple[uuid.UUID, uuid.UUID]) -> None:
    resume_id, job_id = documents
    match = _create(client, resume_id, job_id)

    listed = client.get(URL, params={"resume_id": str(resume_id)}).json()
    assert [m["id"] for m in listed] == [match["id"]]
    assert "result" not in listed[0]  # summaries only
    assert client.get(URL, params={"resume_id": str(uuid.uuid4())}).json() == []
    assert client.get(f"{URL}/{match['id']}").json()["result"]["overall_score"] == match["overall_score"]

    assert client.delete(f"{URL}/{match['id']}").status_code == 204
    assert client.get(f"{URL}/{match['id']}").status_code == 404


def test_unparsed_resume_is_rejected(client: TestClient, test_user: User) -> None:
    resume_id = _insert_resume(test_user.id, status=ParseStatus.PENDING)
    response = client.post(URL, json={"resume_id": str(resume_id), "job_description_id": str(_insert_job(test_user.id))})
    assert response.status_code == 409
    assert "waiting to be analyzed" in response.json()["detail"]


def test_cannot_match_another_users_documents(client: TestClient, test_user: User) -> None:
    other = create_user()
    try:
        other_resume = _insert_resume(other.id)
        response = client.post(
            URL, json={"resume_id": str(other_resume), "job_description_id": str(_insert_job(test_user.id))}
        )
        assert response.status_code == 404
    finally:
        delete_user(other.id)


def test_unknown_ids_return_404(client: TestClient, test_user: User) -> None:
    response = client.post(URL, json={"resume_id": str(uuid.uuid4()), "job_description_id": str(uuid.uuid4())})
    assert response.status_code == 404
    assert client.get(f"{URL}/{uuid.uuid4()}").status_code == 404


def test_embeddings_unavailable_still_scores(
    client: TestClient, fake_llm: FakeLLM, documents: tuple[uuid.UUID, uuid.UUID]
) -> None:
    fake_llm.embed_error = LLMUnavailableError("Ollama is not running")
    body = _create(client, *documents)
    assert body["embedding_model"] is None
    assert body["result"]["semantic_similarity_available"] is False
    assert body["result"]["warnings"]
    semantic = next(c for c in body["result"]["components"] if c["key"] == "semantic")
    assert semantic["score"] is None


def test_match_becomes_stale_after_resume_correction(
    client: TestClient, documents: tuple[uuid.UUID, uuid.UUID]
) -> None:
    resume_id, job_id = documents
    match = _create(client, resume_id, job_id)

    corrected = {**SAMPLE_RESUME_DATA, "skills": {"technical": ["Python", "Redis"], "soft": []}}
    assert client.put(f"/api/v1/resumes/{resume_id}/parsed-data", json=corrected).status_code == 200
    assert client.get(f"{URL}/{match['id']}").json()["is_stale"] is True

    recomputed = _create(client, resume_id, job_id)
    assert recomputed["is_stale"] is False
    assert "Redis" in {s["skill"] for s in recomputed["result"]["matched_skills"]}


def test_deleting_resume_deletes_its_matches(client: TestClient, documents: tuple[uuid.UUID, uuid.UUID]) -> None:
    resume_id, job_id = documents
    match = _create(client, resume_id, job_id)
    assert client.delete(f"/api/v1/resumes/{resume_id}").status_code == 204
    assert client.get(f"{URL}/{match['id']}").status_code == 404
