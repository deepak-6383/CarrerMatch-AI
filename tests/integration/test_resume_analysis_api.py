"""End-to-end tests for /resumes/{id}/analysis against the real database (fake LLM).

Run with:  python -m pytest -m integration
"""

import json
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.base import ParseStatus, utc_now
from app.db.models.resume import Resume
from app.db.models.user import User
from app.services.llm.exceptions import LLMUnavailableError
from tests.factories import SAMPLE_RESUME_DATA
from tests.integration.helpers import FakeLLM, create_user, delete_user, run_db
from tests.integration.test_match_api import _insert_resume

pytestmark = pytest.mark.integration

BULLET = SAMPLE_RESUME_DATA["experience"][1]["highlights"][0]
REVIEW = {
    "suggested_summary": "Backend developer building REST APIs with FastAPI and PostgreSQL.",
    "strengths": ["High-traffic API experience (2M requests/day)."],
    "bullet_rewrites": [
        {"original": BULLET, "improved": "Built React and Django dashboards used by [N] analysts.", "reason": "Result added"},
        {"original": "Invented bullet not in resume.", "improved": "Something.", "reason": "x"},
    ],
    "project_suggestions": [{"project": "Expense Tracker", "suggestion": "Add a GitHub link."}],
}


def _url(resume_id: uuid.UUID) -> str:
    return f"/api/v1/resumes/{resume_id}/analysis"


def test_analyze_stores_rules_and_verified_ai_review(client: TestClient, test_user: User, fake_llm: FakeLLM) -> None:
    resume_id = _insert_resume(test_user.id)
    assert client.get(_url(resume_id)).status_code == 404  # not analyzed yet

    fake_llm.content = json.dumps(REVIEW)
    response = client.post(_url(resume_id))
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["model"] == "fake-chat"
    assert body["is_stale"] is False
    result = body["result"]
    assert result["overall_score"] == body["overall_score"]
    assert {c["key"] for c in result["components"]} >= {"completeness", "descriptions", "achievements"}
    assert "Phone number" in result["missing_sections"]  # the sample resume has no phone number
    ai = result["ai_review"]
    assert [r["original"] for r in ai["bullet_rewrites"]] == [BULLET]  # the invented one was dropped
    assert ai["project_suggestions"][0]["project"] == "Expense Tracker"
    assert any("removed" in w for w in result["warnings"])

    stored = client.get(_url(resume_id)).json()
    assert stored["id"] == body["id"] and stored["result"] == result


def test_reanalysis_replaces_and_staleness_is_detected(client: TestClient, test_user: User, fake_llm: FakeLLM) -> None:
    resume_id = _insert_resume(test_user.id)
    fake_llm.content = json.dumps(REVIEW)
    first = client.post(_url(resume_id)).json()

    async def touch(session: AsyncSession) -> None:
        await session.execute(update(Resume).where(Resume.id == resume_id).values(updated_at=utc_now()))
        await session.commit()

    run_db(touch)
    assert client.get(_url(resume_id)).json()["is_stale"] is True

    second = client.post(_url(resume_id)).json()
    assert second["id"] == first["id"]  # one analysis per resume, replaced
    assert second["is_stale"] is False


def test_rule_report_is_returned_when_the_ai_is_down(client: TestClient, test_user: User, fake_llm: FakeLLM) -> None:
    resume_id = _insert_resume(test_user.id)
    fake_llm.error = LLMUnavailableError("down")

    response = client.post(_url(resume_id))
    assert response.status_code == 200
    body = response.json()
    assert body["model"] is None
    assert body["result"]["ai_review"] is None
    assert "unavailable" in body["result"]["warnings"][0]
    assert body["result"]["components"]


def test_unparsed_and_foreign_resumes_are_refused(client: TestClient, test_user: User) -> None:
    pending = _insert_resume(test_user.id, status=ParseStatus.PENDING)
    response = client.post(_url(pending))
    assert response.status_code == 409
    assert "not been analyzed" in response.json()["detail"]

    other = create_user()
    try:
        foreign = _insert_resume(other.id)
        assert client.post(_url(foreign)).status_code == 404
        assert client.get(_url(foreign)).status_code == 404
    finally:
        delete_user(other.id)
    assert client.post(_url(uuid.uuid4())).status_code == 404


def test_analysis_is_deleted_with_its_resume(client: TestClient, test_user: User, fake_llm: FakeLLM) -> None:
    resume_id = _insert_resume(test_user.id)
    fake_llm.content = json.dumps(REVIEW)
    assert client.post(_url(resume_id)).status_code == 200
    assert client.delete(f"/api/v1/resumes/{resume_id}").status_code == 204
    assert client.get(_url(resume_id)).status_code == 404
