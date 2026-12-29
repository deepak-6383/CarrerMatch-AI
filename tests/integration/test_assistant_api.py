"""End-to-end API tests for /assistant against the real database (pgvector), with a fake LLM.

Run with:  python -m pytest -m integration
"""

import json
import uuid
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.models.document_chunk import DocumentChunk
from app.db.models.user import User
from app.main import app
from app.services.llm.exceptions import LLMError, LLMUnavailableError
from app.services.rag.assistant import NO_DOCUMENTS_ANSWER, OFF_TOPIC_ANSWER
from tests.integration.helpers import FakeLLM, create_user, delete_user, run_db
from tests.integration.test_match_api import _insert_job, _insert_resume

pytestmark = pytest.mark.integration

URL = "/api/v1/assistant"


def _answer(text: str, cited: list[int], insufficient: bool = False) -> str:
    return json.dumps({"answer": text, "cited_sources": cited, "insufficient_context": insufficient})


@pytest.fixture
def any_similarity(test_user: User) -> Iterator[None]:
    """Fake embeddings are word-overlap vectors, so disable the relevance gate for tests about answering."""
    settings = get_settings().model_copy(update={"rag_min_similarity": 0.0})
    app.dependency_overrides[get_settings] = lambda: settings
    yield


def _chunk_count(user_id: uuid.UUID) -> int:
    async def work(session: AsyncSession) -> int:
        return await session.scalar(select(func.count()).select_from(DocumentChunk).where(DocumentChunk.user_id == user_id)) or 0

    return run_db(work)


def _ask(client: TestClient, question: str, **scope: uuid.UUID) -> dict:
    response = client.post(f"{URL}/ask", json={"question": question, **{k: str(v) for k, v in scope.items()}})
    assert response.status_code == 200, response.text
    return response.json()


def test_ask_indexes_documents_and_cites_sources(
    client: TestClient, test_user: User, fake_llm: FakeLLM, any_similarity: None
) -> None:
    _insert_resume(test_user.id)
    _insert_job(test_user.id)
    fake_llm.content = _answer("You built REST APIs with FastAPI [1].", [1])

    body = _ask(client, "What experience do I have with FastAPI?")

    assert body["insufficient_context"] is False
    assert body["answer"] == "You built REST APIs with FastAPI [1]."
    assert body["model"] == "fake-chat"
    assert body["embedding_model"] == "fake-embed"
    [source] = body["sources"]
    assert source["ref"] == 1
    assert source["document_type"] in ("resume", "job_description")
    assert source["excerpt"]
    assert _chunk_count(test_user.id) == 13  # 7 resume + 6 job description chunks


def test_index_endpoint_is_incremental(client: TestClient, test_user: User) -> None:
    _insert_resume(test_user.id)
    first = client.post(f"{URL}/index").json()
    assert first == {"documents_indexed": 1, "chunks_created": 7}
    assert client.post(f"{URL}/index").json() == {"documents_indexed": 0, "chunks_created": 0}

    _insert_job(test_user.id)
    assert client.post(f"{URL}/index").json() == {"documents_indexed": 1, "chunks_created": 6}


def test_no_documents_answers_without_llm(client: TestClient, test_user: User, fake_llm: FakeLLM) -> None:
    fake_llm.error = LLMError("the chat model must not be called")
    body = _ask(client, "What is my degree?")
    assert body["answer"] == NO_DOCUMENTS_ANSWER
    assert body["insufficient_context"] is True
    assert body["model"] is None and body["sources"] == []


def test_off_topic_question_answers_without_llm(client: TestClient, test_user: User, fake_llm: FakeLLM) -> None:
    _insert_resume(test_user.id)
    fake_llm.error = LLMError("the chat model must not be called")
    body = _ask(client, "Capital of France?")  # no word in common with the resume
    assert body["answer"] == OFF_TOPIC_ANSWER
    assert body["insufficient_context"] is True


def test_scope_limits_sources_to_selected_document(
    client: TestClient, test_user: User, fake_llm: FakeLLM, any_similarity: None
) -> None:
    _insert_resume(test_user.id)
    job_id = _insert_job(test_user.id)
    fake_llm.content = _answer("Answer [1] [2] [3].", [1, 2, 3])

    body = _ask(client, "What does the job require?", job_description_id=job_id)
    assert len(body["sources"]) == 3
    assert {s["document_type"] for s in body["sources"]} == {"job_description"}
    assert {s["document_id"] for s in body["sources"]} == {str(job_id)}


def test_made_up_citations_are_removed(
    client: TestClient, test_user: User, fake_llm: FakeLLM, any_similarity: None
) -> None:
    _insert_resume(test_user.id)
    fake_llm.content = _answer("You know Python [1] and Rust [42].", [1, 42])
    body = _ask(client, "What languages do I know?")
    assert body["answer"] == "You know Python [1] and Rust."
    assert [s["ref"] for s in body["sources"]] == [1]


def test_match_analysis_is_added_for_a_matched_pair(
    client: TestClient, test_user: User, fake_llm: FakeLLM, any_similarity: None
) -> None:
    resume_id, job_id = _insert_resume(test_user.id), _insert_job(test_user.id)
    match = client.post("/api/v1/matches", json={"resume_id": str(resume_id), "job_description_id": str(job_id)})
    assert match.status_code == 200
    # top_k=6 document chunks, so the match analysis is source 7.
    fake_llm.content = _answer("You are missing Redis [7].", [7])

    body = _ask(client, "Which skills am I missing for the job?")
    [source] = body["sources"]
    assert source["document_type"] == "match_analysis"
    assert source["document_id"] == match.json()["id"]
    assert "Missing skills: Redis (mandatory)" in source["excerpt"]
    assert source["similarity"] is None


def test_other_users_documents_are_never_used(client: TestClient, test_user: User, fake_llm: FakeLLM) -> None:
    other = create_user()
    try:
        _insert_resume(other.id)
        other_job = _insert_job(other.id)
        # The other user's documents are invisible: as far as this user is concerned there are none...
        assert _ask(client, "What is my degree?")["answer"] == NO_DOCUMENTS_ANSWER
        # ...and naming one of them explicitly is a 404, not a leak.
        response = client.post(f"{URL}/ask", json={"question": "What is required?", "job_description_id": str(other_job)})
        assert response.status_code == 404
    finally:
        delete_user(other.id)


def test_deleting_a_document_deletes_its_chunks(client: TestClient, test_user: User) -> None:
    resume_id = _insert_resume(test_user.id)
    client.post(f"{URL}/index")
    assert _chunk_count(test_user.id) == 7
    assert client.delete(f"/api/v1/resumes/{resume_id}").status_code == 204
    assert _chunk_count(test_user.id) == 0


def test_embedding_service_down_returns_503(client: TestClient, test_user: User, fake_llm: FakeLLM) -> None:
    _insert_resume(test_user.id)
    fake_llm.embed_error = LLMUnavailableError("Ollama is not running")
    response = client.post(f"{URL}/ask", json={"question": "What is my degree?"})
    assert response.status_code == 503


def test_question_validation(client: TestClient, test_user: User) -> None:
    assert client.post(f"{URL}/ask", json={"question": "  "}).status_code == 422
    assert client.post(f"{URL}/ask", json={"question": "x" * 1001}).status_code == 422
