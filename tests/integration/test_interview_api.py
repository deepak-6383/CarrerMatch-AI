"""End-to-end tests for /interviews against the real database (fake LLM).

The TestClient runs background tasks before returning, so question generation has finished
when the POST returns.  Run with:  python -m pytest -m integration
"""

import json
import uuid

import pytest
from fastapi.testclient import TestClient

from app.db.base import ParseStatus
from app.db.models.user import User
from app.services.llm.exceptions import LLMUnavailableError
from tests.integration.helpers import FakeLLM
from tests.integration.test_match_api import _insert_job, _insert_resume

pytestmark = pytest.mark.integration

URL = "/api/v1/interviews"
CRITERIA = ["Explains the approach", "Gives a concrete example", "States the result"]


def _set(*questions: dict) -> str:
    return json.dumps({"questions": [{"criteria": CRITERIA, "resume_evidence": "", "project": "", **q} for q in questions]})


TECHNICAL = _set(
    {
        "question": "How did you reduce PostgreSQL query latency?",
        "focus": "PostgreSQL",
        "resume_evidence": "Reduced PostgreSQL query latency by 40%",
        "suggested_answer": "I added indexes and tuned queries, reducing latency by 40%.",
    }
)
JOB_SPECIFIC = _set({"question": "How would you use Redis in our payments APIs?", "focus": "Redis", "suggested_answer": "I have not used Redis yet, but ..."})
PROJECT = _set(
    {"question": "Why did you choose Django for Expense Tracker?", "focus": "Django", "project": "Expense Tracker", "suggested_answer": "Django gave me ..."},
    {"question": "Tell me about your mobile game.", "focus": "Unity", "project": "Space Game", "suggested_answer": "..."},  # not in resume
)
HR = _set({"question": "Tell me about a time you disagreed with a teammate.", "focus": "Teamwork", "suggested_answer": "I improved throughput by 300%."})
EVALUATION = json.dumps(
    {
        "criteria": [
            {"criterion_number": 1, "status": "met", "feedback": "Clear.", "answer_quote": "added composite indexes"},
            {"criterion_number": 2, "status": "partially_met", "feedback": "Vague.", "answer_quote": ""},
            {"criterion_number": 3, "status": "not_met", "feedback": "No result.", "answer_quote": ""},
        ],
        "strengths": ["Names a concrete technique."],
        "improvements": ["State the measured result, e.g. [X%]."],
    }
)
ANSWER = "I profiled the slow queries and added composite indexes on the filter columns, then checked the plans."


def test_generate_answer_and_evaluate(client: TestClient, test_user: User, fake_llm: FakeLLM) -> None:
    resume_id = _insert_resume(test_user.id)
    fake_llm.responses = [TECHNICAL, PROJECT, HR]  # 3 questions: technical, project, hr
    response = client.post(URL, json={"resume_id": str(resume_id), "question_count": 3})
    assert response.status_code == 202, response.text
    interview_id = response.json()["id"]

    body = client.get(f"{URL}/{interview_id}").json()
    assert body["status"] == "ready" and body["model"] == "fake-chat"
    questions = body["questions"]
    assert [(q["position"], q["category"]) for q in questions] == [(1, "technical"), (2, "project"), (3, "hr")]
    assert questions[0]["resume_evidence"] == "Reduced PostgreSQL query latency by 40%"
    assert questions[2]["suggested_answer"] is None  # "300%" is not in the resume
    assert any("1 AI question(s) were removed" in w for w in body["warnings"])  # the invented project
    assert body["answered_count"] == 0 and body["average_score"] is None and body["skill_gaps"] == []

    fake_llm.content = EVALUATION
    answered = client.put(f"{URL}/{interview_id}/questions/{questions[0]['id']}/answer", json={"answer": ANSWER})
    assert answered.status_code == 200, answered.text
    result = answered.json()
    evaluation = result["questions"][0]["evaluation"]
    assert evaluation["score"] == 50 and evaluation["rating"] == "needs_work"
    assert result["questions"][0]["answer"] == ANSWER
    assert result["answered_count"] == 1 and result["average_score"] == 50
    assert result["prep_topics"][0]["topic"] == "PostgreSQL" and result["prep_topics"][0]["source"] == "answer"

    listed = client.get(URL, params={"resume_id": str(resume_id)}).json()
    assert [i["id"] for i in listed] == [interview_id] and listed[0]["average_score"] == 50


def test_job_interview_includes_job_questions_and_skill_gaps(client: TestClient, test_user: User, fake_llm: FakeLLM) -> None:
    resume_id, job_id = _insert_resume(test_user.id), _insert_job(test_user.id)
    fake_llm.responses = [TECHNICAL, JOB_SPECIFIC, PROJECT, HR]
    created = client.post(URL, json={"resume_id": str(resume_id), "job_description_id": str(job_id), "question_count": 4})
    assert created.status_code == 202, created.text
    body = client.get(f"{URL}/{created.json()['id']}").json()
    assert body["status"] == "ready"
    assert body["job_title"] == "Senior Backend Engineer (Python)"
    assert "job_specific" in [q["category"] for q in body["questions"]]
    assert "Redis" in body["skill_gaps"]  # mandatory in the job, absent from the resume
    assert any(t["topic"] == "Redis" and t["source"] == "skill_gap" for t in body["prep_topics"])


def test_failed_generation_can_be_retried(client: TestClient, test_user: User, fake_llm: FakeLLM) -> None:
    resume_id = _insert_resume(test_user.id)
    fake_llm.error = LLMUnavailableError("down")
    interview_id = client.post(URL, json={"resume_id": str(resume_id), "question_count": 3}).json()["id"]
    failed = client.get(f"{URL}/{interview_id}").json()
    assert failed["status"] == "failed" and "Ollama" in failed["error_message"]
    assert failed["questions"] == []

    fake_llm.error = None
    fake_llm.responses = [TECHNICAL, PROJECT, HR]
    assert client.post(f"{URL}/{interview_id}/retry").status_code == 202
    retried = client.get(f"{URL}/{interview_id}").json()
    assert retried["status"] == "ready" and retried["error_message"] is None and len(retried["questions"]) == 3
    assert client.post(f"{URL}/{interview_id}/retry").status_code == 409  # already has questions


def test_validation_and_ownership(client: TestClient, test_user: User, fake_llm: FakeLLM) -> None:
    pending = _insert_resume(test_user.id, status=ParseStatus.PENDING)
    assert client.post(URL, json={"resume_id": str(pending)}).status_code == 409
    resume_id = _insert_resume(test_user.id)
    assert client.post(URL, json={"resume_id": str(uuid.uuid4())}).status_code == 404
    assert client.post(URL, json={"resume_id": str(resume_id), "job_description_id": str(uuid.uuid4())}).status_code == 404
    assert client.post(URL, json={"resume_id": str(resume_id), "question_count": 2}).status_code == 422

    fake_llm.responses = [TECHNICAL, PROJECT, HR]
    interview_id = client.post(URL, json={"resume_id": str(resume_id), "question_count": 3}).json()["id"]
    question_id = client.get(f"{URL}/{interview_id}").json()["questions"][0]["id"]
    answer_url = f"{URL}/{interview_id}/questions/{question_id}/answer"
    assert client.put(answer_url, json={"answer": "  yes  "}).status_code == 422  # too short
    assert client.put(f"{URL}/{interview_id}/questions/{uuid.uuid4()}/answer", json={"answer": ANSWER}).status_code == 404

    fake_llm.error = LLMUnavailableError("down")
    assert client.put(answer_url, json={"answer": ANSWER}).status_code == 503
    assert client.get(f"{URL}/{interview_id}").json()["questions"][0]["answer"] is None  # nothing stored

    assert client.delete(f"{URL}/{interview_id}").status_code == 204
    assert client.get(f"{URL}/{interview_id}").status_code == 404


def test_deleting_the_resume_deletes_its_interviews(client: TestClient, test_user: User, fake_llm: FakeLLM) -> None:
    resume_id = _insert_resume(test_user.id)
    fake_llm.responses = [TECHNICAL, PROJECT, HR]
    interview_id = client.post(URL, json={"resume_id": str(resume_id), "question_count": 3}).json()["id"]
    assert client.delete(f"/api/v1/resumes/{resume_id}").status_code == 204
    assert client.get(f"{URL}/{interview_id}").status_code == 404
