"""End-to-end API tests for /agent against the real database, with a fake LLM as the planner.

Run with:  python -m pytest -m integration
"""

import hashlib
import json
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_current_user
from app.db.base import ParseStatus
from app.db.models.agent import AgentThread
from app.db.models.job_description import JobDescription
from app.db.models.user import User
from app.main import app
from app.services.llm.exceptions import LLMUnavailableError
from tests.factories import SAMPLE_JOB_DATA, SAMPLE_JOB_DESCRIPTION
from tests.integration.helpers import FakeLLM, create_user, delete_user, run_db
from tests.integration.test_match_api import _insert_job, _insert_resume

pytestmark = pytest.mark.integration

URL = "/api/v1/agent"

DATA_ANALYST_JOB = {
    **SAMPLE_JOB_DATA,
    "job_title": "Data Analyst",
    "company_name": "Acme Corp",
    "experience": {"min_years": 2, "max_years": None, "description": "2+ years"},
    "mandatory_skills": ["SQL", "Tableau", "Excel", "Statistics"],
    "preferred_skills": ["Power BI"],
    "responsibilities": ["Build dashboards for the sales team."],
    "technical_qualifications": [],
}


def _insert_job_with(user_id: uuid.UUID, data: dict) -> uuid.UUID:
    async def work(session: AsyncSession) -> uuid.UUID:
        job = JobDescription(
            user_id=user_id,
            raw_text=SAMPLE_JOB_DESCRIPTION,
            text_hash=hashlib.sha256(uuid.uuid4().bytes).hexdigest(),
            status=ParseStatus.PARSED,
            parsed_data=data,
        )
        session.add(job)
        await session.commit()
        return job.id

    return run_db(work)


def _plan(fake_llm: FakeLLM, intent: str, **refs: str) -> None:
    fake_llm.content = json.dumps({"intent": intent, **refs})


def _chat(client: TestClient, message: str, thread_id: str | None = None, expected: int = 200) -> dict:
    response = client.post(f"{URL}/chat", json={"message": message, "thread_id": thread_id})
    assert response.status_code == expected, response.text
    return response.json()


def test_list_documents_and_conversation_is_saved(client: TestClient, test_user: User, fake_llm: FakeLLM) -> None:
    _insert_resume(test_user.id)
    _plan(fake_llm, "list_documents")

    body = _chat(client, "What have I uploaded?")
    assert body["status"] == "completed"
    assert body["intent"] == "list_documents"
    assert "priya_sharma.pdf" in body["reply"]
    assert [s["node"] for s in body["steps"]] == ["understand", "list_documents"]

    [thread] = client.get(f"{URL}/threads").json()
    assert thread["id"] == body["thread_id"] and thread["title"] == "What have I uploaded?"
    detail = client.get(f"{URL}/threads/{body['thread_id']}").json()
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant"]
    assert detail["messages"][1]["content"] == body["reply"]


def test_career_plan_scores_every_job_and_plans_for_the_best(
    client: TestClient, test_user: User, fake_llm: FakeLLM
) -> None:
    resume_id = _insert_resume(test_user.id)
    backend_job = _insert_job(test_user.id)
    _insert_job_with(test_user.id, DATA_ANALYST_JOB)
    _plan(fake_llm, "career_plan")

    body = _chat(client, "Which job should I apply to and what should I improve?")
    assert body["status"] == "completed"
    assert [s["node"] for s in body["steps"]] == ["understand", "resolve", "rank_jobs", "improvement_plan"]
    ranking = body["data"]["ranking"]
    assert len(ranking) == 2
    assert ranking[0]["job_description_id"] == str(backend_job)  # the backend job fits a backend developer
    assert ranking[0]["overall_score"] > ranking[1]["overall_score"]
    assert "What to improve for Senior Backend Engineer" in body["reply"]

    # The matches were stored by the Phase 4 service, and are reused the next time.
    stored = client.get("/api/v1/matches", params={"resume_id": str(resume_id)}).json()
    assert len(stored) == 2
    again = _chat(client, "And again?", body["thread_id"])
    assert all(o["reused_existing"] for o in again["data"]["ranking"])


def test_delete_requires_confirmation(client: TestClient, test_user: User, fake_llm: FakeLLM) -> None:
    _insert_resume(test_user.id)
    job_id = _insert_job(test_user.id)
    _plan(fake_llm, "delete_job_description", job_reference="the Nimbus job")

    body = _chat(client, "Delete the Nimbus job")
    assert body["status"] == "awaiting_confirmation"
    assert body["pending_action"]["target_id"] == str(job_id)
    assert client.get(f"/api/v1/job-descriptions/{job_id}").status_code == 200  # not deleted yet

    confirmed = client.post(f"{URL}/threads/{body['thread_id']}/confirm", json={"approved": True})
    assert confirmed.status_code == 200, confirmed.text
    assert confirmed.json()["status"] == "completed"
    assert client.get(f"/api/v1/job-descriptions/{job_id}").status_code == 404

    # A confirmation can only be used once.
    again = client.post(f"{URL}/threads/{body['thread_id']}/confirm", json={"approved": True})
    assert again.status_code == 409
    messages = client.get(f"{URL}/threads/{body['thread_id']}").json()["messages"]
    assert messages[2]["content"].startswith("Confirmed: Permanently delete the job description")


def test_cancel_keeps_the_document(client: TestClient, test_user: User, fake_llm: FakeLLM) -> None:
    job_id = _insert_job(test_user.id)
    _plan(fake_llm, "delete_job_description", job_reference="Nimbus")
    body = _chat(client, "Remove the Nimbus job")

    cancelled = client.post(f"{URL}/threads/{body['thread_id']}/confirm", json={"approved": False})
    assert cancelled.status_code == 200
    assert "was not deleted" in cancelled.json()["reply"]
    assert client.get(f"/api/v1/job-descriptions/{job_id}").status_code == 200
    assert client.get(f"{URL}/threads/{body['thread_id']}").json()["pending_action"] is None


def test_a_new_message_cancels_the_pending_action(client: TestClient, test_user: User, fake_llm: FakeLLM) -> None:
    job_id = _insert_job(test_user.id)
    _plan(fake_llm, "delete_job_description", job_reference="Nimbus")
    body = _chat(client, "Delete the Nimbus job")

    _plan(fake_llm, "help")
    follow_up = _chat(client, "Actually, what can you do?", body["thread_id"])
    assert "has been cancelled" in follow_up["reply"]
    assert client.post(f"{URL}/threads/{body['thread_id']}/confirm", json={"approved": True}).status_code == 409
    assert client.get(f"/api/v1/job-descriptions/{job_id}").status_code == 200


def test_expired_confirmation_is_rejected(client: TestClient, test_user: User, fake_llm: FakeLLM) -> None:
    job_id = _insert_job(test_user.id)
    _plan(fake_llm, "delete_job_description", job_reference="Nimbus")
    body = _chat(client, "Delete the Nimbus job")
    thread_id = uuid.UUID(body["thread_id"])

    async def expire(session: AsyncSession) -> None:
        pending = {**body["pending_action"], "expires_at": (datetime.now(UTC) - timedelta(minutes=1)).isoformat()}
        await session.execute(update(AgentThread).where(AgentThread.id == thread_id).values(pending_action=pending))
        await session.commit()

    run_db(expire)
    response = client.post(f"{URL}/threads/{thread_id}/confirm", json={"approved": True})
    assert response.status_code == 409
    assert "expired" in response.json()["detail"]
    assert client.get(f"/api/v1/job-descriptions/{job_id}").status_code == 200


def test_ambiguous_reference_asks_a_question(client: TestClient, test_user: User, fake_llm: FakeLLM) -> None:
    _insert_resume(test_user.id)
    _insert_resume(test_user.id)  # two resumes with the same name
    _insert_job(test_user.id)
    _plan(fake_llm, "delete_resume", resume_reference="my resume")
    body = _chat(client, "Delete my resume")
    assert body["status"] == "needs_clarification"
    assert body["pending_action"] is None


def test_other_users_conversations_are_invisible(client: TestClient, test_user: User, fake_llm: FakeLLM) -> None:
    _plan(fake_llm, "help")
    body = _chat(client, "Hi")
    other = create_user()
    try:
        app.dependency_overrides[get_current_user] = lambda: other
        thread = body["thread_id"]
        assert client.get(f"{URL}/threads/{thread}").status_code == 404
        assert client.post(f"{URL}/threads/{thread}/confirm", json={"approved": True}).status_code == 404
        _chat(client, "Hi", thread, expected=404)
        assert client.get(f"{URL}/threads").json() == []
    finally:
        app.dependency_overrides[get_current_user] = lambda: test_user
        delete_user(other.id)


def test_llm_unavailable_returns_503_and_saves_nothing(client: TestClient, test_user: User, fake_llm: FakeLLM) -> None:
    fake_llm.error = LLMUnavailableError("Ollama is not running")
    _chat(client, "What have I uploaded?", expected=503)
    assert client.get(f"{URL}/threads").json() == []


def test_delete_thread(client: TestClient, test_user: User, fake_llm: FakeLLM) -> None:
    _plan(fake_llm, "help")
    body = _chat(client, "Hi")
    assert client.delete(f"{URL}/threads/{body['thread_id']}").status_code == 204
    assert client.get(f"{URL}/threads/{body['thread_id']}").status_code == 404


def test_message_validation(client: TestClient, test_user: User) -> None:
    assert client.post(f"{URL}/chat", json={"message": "   "}).status_code == 422
    assert client.post(f"{URL}/chat", json={"message": "x" * 2001}).status_code == 422
