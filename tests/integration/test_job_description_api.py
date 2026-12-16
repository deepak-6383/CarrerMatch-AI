"""End-to-end API tests for /job-descriptions against the real database, with a fake LLM.

Run with:  python -m pytest -m integration
"""

import json
import uuid

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_current_user
from app.db.models.user import User
from app.main import app
from app.services.llm.exceptions import LLMTimeoutError
from tests.factories import SAMPLE_JOB_DESCRIPTION
from tests.integration.helpers import FakeLLM, create_user, delete_user

pytestmark = pytest.mark.integration

URL = "/api/v1/job-descriptions"

LLM_OUTPUT = {
    "job_title": "Senior Backend Engineer (Python)",
    "company_name": "Nimbus Fintech",
    "location": "Bengaluru, India",
    "experience": {"min_years": 4, "max_years": 6, "description": "4-6 years of professional experience"},
    "mandatory_skills": ["Python", "FastAPI", "PostgreSQL", "Redis", "Docker", "Terraform"],
    "preferred_skills": ["Kubernetes", "AWS"],
    "education_requirements": ["Bachelor's degree in Computer Science or a related field"],
    "responsibilities": ["Design, build and maintain scalable REST APIs using Python and FastAPI."],
}


@pytest.fixture
def llm(fake_llm: FakeLLM, test_user: User) -> FakeLLM:
    fake_llm.content = json.dumps(LLM_OUTPUT)
    return fake_llm


def _create(client: TestClient, text: str = SAMPLE_JOB_DESCRIPTION, **extra: object) -> dict:
    response = client.post(URL, json={"text": text, **extra})
    assert response.status_code == 202, response.text
    return response.json()


def test_create_stores_text_and_analyzes_in_background(client: TestClient, llm: FakeLLM) -> None:
    body = _create(client, source_url="https://careers.example.com/jobs/123")
    assert body["status"] == "pending"
    assert body["job_title"] is None  # not analyzed yet when the response is sent
    assert body["source_url"] == "https://careers.example.com/jobs/123"

    detail = client.get(f"{URL}/{body['id']}").json()
    assert detail["status"] == "parsed"
    assert detail["job_title"] == "Senior Backend Engineer (Python)"
    assert detail["company_name"] == "Nimbus Fintech"
    data = detail["parsed_data"]
    assert data["mandatory_skills"] == ["Python", "FastAPI", "PostgreSQL", "Redis", "Docker"]  # no "Terraform"
    assert data["preferred_skills"] == ["Kubernetes", "AWS"]
    assert data["experience"]["min_years"] == 4


def test_list_shows_title_and_company(client: TestClient, llm: FakeLLM) -> None:
    job_id = _create(client)["id"]
    items = client.get(URL).json()
    assert [(i["id"], i["company_name"]) for i in items] == [(job_id, "Nimbus Fintech")]
    assert "raw_text" not in items[0]


def test_duplicate_is_rejected_even_with_extra_whitespace(client: TestClient, llm: FakeLLM) -> None:
    _create(client)
    # Same content, different whitespace (as happens when copying from different websites).
    response = client.post(URL, json={"text": "  " + SAMPLE_JOB_DESCRIPTION.replace("\n", " \t\n") + "  "})
    assert response.status_code == 409


@pytest.mark.parametrize(
    "payload",
    [{"text": "Python developer needed."}, {"text": SAMPLE_JOB_DESCRIPTION, "source_url": "ftp:/bad"}, {}],
    ids=["too-short", "bad-url", "missing-text"],
)
def test_invalid_input_is_rejected(client: TestClient, llm: FakeLLM, payload: dict) -> None:
    assert client.post(URL, json=payload).status_code == 422


def test_user_can_review_and_correct_requirements(client: TestClient, llm: FakeLLM) -> None:
    job_id = _create(client)["id"]
    reviewed = client.get(f"{URL}/{job_id}").json()["parsed_data"]
    reviewed["preferred_skills"].append("Kafka")
    reviewed["experience"]["min_years"] = 5

    response = client.put(f"{URL}/{job_id}/parsed-data", json=reviewed)

    assert response.status_code == 200
    body = response.json()
    assert body["is_user_edited"] is True
    assert "Kafka" in body["parsed_data"]["preferred_skills"]
    assert body["parsed_data"]["experience"]["min_years"] == 5


def test_invalid_correction_is_rejected(client: TestClient, llm: FakeLLM) -> None:
    job_id = _create(client)["id"]
    response = client.put(f"{URL}/{job_id}/parsed-data", json={"experience": {"min_years": -2}})
    assert response.status_code == 422


def test_failed_analysis_is_recorded_and_can_be_retried(client: TestClient, llm: FakeLLM) -> None:
    llm.error = LLMTimeoutError("read timeout after 120s")
    job_id = _create(client)["id"]

    failed = client.get(f"{URL}/{job_id}").json()
    assert failed["status"] == "failed"
    assert "took too long" in failed["error_message"]

    llm.error = None
    assert client.post(f"{URL}/{job_id}/parse").status_code == 202
    assert client.get(f"{URL}/{job_id}").json()["status"] == "parsed"


def test_delete_job_description(client: TestClient, llm: FakeLLM) -> None:
    job_id = _create(client)["id"]
    assert client.delete(f"{URL}/{job_id}").status_code == 204
    assert client.get(f"{URL}/{job_id}").status_code == 404
    assert client.get(f"{URL}/{uuid.uuid4()}").status_code == 404


def test_users_cannot_access_each_others_job_descriptions(client: TestClient, llm: FakeLLM) -> None:
    job_id = _create(client)["id"]

    other_user = create_user()
    try:
        app.dependency_overrides[get_current_user] = lambda: other_user
        assert client.get(f"{URL}/{job_id}").status_code == 404
        assert client.put(f"{URL}/{job_id}/parsed-data", json={}).status_code == 404
        assert client.get(URL).json() == []
    finally:
        delete_user(other_user.id)
