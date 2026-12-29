"""End-to-end test for GET /dashboard against the real database (fake LLM).

Run with:  python -m pytest -m integration
"""

from fastapi.testclient import TestClient

import pytest

from app.db.models.user import User
from tests.integration.helpers import FakeLLM
from tests.integration.test_interview_api import EVALUATION, HR, PROJECT, TECHNICAL
from tests.integration.test_match_api import _insert_job, _insert_resume

pytestmark = pytest.mark.integration

URL = "/api/v1/dashboard"


def test_empty_dashboard(client: TestClient, test_user: User) -> None:
    body = client.get(URL).json()
    assert body["resumes"] == {"total": 0, "analyzed": 0, "latest": None}
    assert body["matches"]["total"] == 0 and body["matches"]["average_score"] is None and body["matches"]["best"] is None
    assert body["applications"]["total"] == 0 and body["applications"]["by_status"]["saved"] == 0
    assert body["skill_gaps"] == {"resume_filename": None, "jobs_compared": 0, "gaps": []}
    assert body["interviews"] == {"total": 0, "answered_questions": 0, "average_score": None}
    assert body["recent_activity"] == []


def test_dashboard_summarizes_the_job_search(client: TestClient, test_user: User, fake_llm: FakeLLM) -> None:
    resume_id = _insert_resume(test_user.id)
    job_ids = [_insert_job(test_user.id), _insert_job(test_user.id)]
    scores = []
    for job_id in job_ids:
        match = client.post("/api/v1/matches", json={"resume_id": str(resume_id), "job_description_id": str(job_id)})
        assert match.status_code in (200, 201), match.text
        scores.append(match.json()["overall_score"])

    # One application goes saved -> applied -> interviewing -> rejected, one stays saved.
    first = client.post("/api/v1/applications", json={"job_description_id": str(job_ids[0]), "status": "saved"}).json()
    for status in ("applied", "interviewing", "rejected"):
        assert client.post(f"/api/v1/applications/{first['id']}/status", json={"status": status}).status_code == 200
    client.post("/api/v1/applications", json={"job_description_id": str(job_ids[1]), "status": "saved"})

    fake_llm.responses = [TECHNICAL, PROJECT, HR]
    interview = client.post("/api/v1/interviews", json={"resume_id": str(resume_id), "question_count": 3}).json()
    question_id = client.get(f"/api/v1/interviews/{interview['id']}").json()["questions"][0]["id"]
    fake_llm.content = EVALUATION
    answer = "I profiled the slow queries and added composite indexes on the filter columns."
    client.put(f"/api/v1/interviews/{interview['id']}/questions/{question_id}/answer", json={"answer": answer})

    body = client.get(URL).json()
    assert body["resumes"]["total"] == 1 and body["resumes"]["analyzed"] == 1
    assert body["resumes"]["latest"]["filename"] == "priya_sharma.pdf" and body["resumes"]["latest"]["quality_score"] is None
    assert body["jobs"] == {"total": 2, "analyzed": 2}

    matches = body["matches"]
    assert matches["total"] == 2 and matches["average_score"] == round(sum(scores) / 2)
    assert matches["best"]["overall_score"] == max(scores) and len(matches["recent"]) == 2
    assert sum(matches["by_rating"].values()) == 2

    apps = body["applications"]
    assert apps["total"] == 2 and apps["saved"] == 1 and apps["rejected"] == 1 and apps["accepted"] == 0
    assert apps["applied"] == 1 and apps["interview_opportunities"] == 1  # from the history, though now rejected
    assert apps["active"] == 0 and apps["by_status"]["rejected"] == 1

    gaps = body["skill_gaps"]
    assert gaps["resume_filename"] == "priya_sharma.pdf" and gaps["jobs_compared"] == 2
    redis = next(g for g in gaps["gaps"] if g["skill"] == "Redis")
    assert redis["job_count"] == 2  # missing for both jobs

    assert body["interviews"] == {"total": 1, "answered_questions": 1, "average_score": 50}

    kinds = [a["kind"] for a in body["recent_activity"]]
    assert len(kinds) == 10  # capped
    assert kinds[0] == "interview_started"  # newest first
    assert {"application_status", "match_computed"} <= set(kinds)
    times = [a["at"] for a in body["recent_activity"]]
    assert times == sorted(times, reverse=True)
