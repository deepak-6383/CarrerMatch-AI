"""End-to-end API tests for /resumes against the real database, with a fake LLM.

Each test gets its own temporary user; deleting it afterwards cascades to its resumes.
Run with:  python -m pytest -m integration
"""

import json
import uuid
from dataclasses import dataclass
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_current_user
from app.core.config import Settings, get_settings
from app.db.models.user import User
from app.main import app
from app.services.llm.exceptions import LLMUnavailableError
from tests.factories import make_pdf
from tests.integration.helpers import FakeLLM, create_user, delete_user

pytestmark = pytest.mark.integration

LLM_OUTPUT = {
    "contact": {"full_name": "Priya Sharma", "email": "priya.sharma.dev@example.com"},
    "summary": "Backend developer with 3 years of experience.",
    "skills": {"technical": ["Python", "FastAPI", "PostgreSQL"], "soft": ["Communication"]},
    "experience": [{"job_title": "Software Engineer", "company": "Acme Analytics Pvt Ltd", "highlights": []}],
}


@dataclass
class Api:
    client: TestClient
    llm: FakeLLM
    user: User

    def upload(self, pdf: bytes, filename: str = "resume.pdf", content_type: str = "application/pdf") -> Any:
        return self.client.post("/api/v1/resumes", files={"file": (filename, pdf, content_type)})


@pytest.fixture
def api(client: TestClient, fake_llm: FakeLLM, test_user: User) -> Api:
    fake_llm.content = json.dumps(LLM_OUTPUT)
    return Api(client=client, llm=fake_llm, user=test_user)


def test_upload_extracts_text_and_parses_in_background(api: Api) -> None:
    response = api.upload(make_pdf())
    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "pending"  # response is sent before parsing starts
    assert "Priya Sharma" in body["extracted_text"]
    assert body["page_count"] == 1

    # TestClient finishes background tasks before returning, so parsing is complete now.
    detail = api.client.get(f"/api/v1/resumes/{body['id']}").json()
    assert detail["status"] == "parsed"
    assert detail["parsed_at"] is not None
    assert detail["parsed_data"]["contact"]["full_name"] == "Priya Sharma"
    assert detail["parsed_data"]["contact"]["phone"] == "+91 98765 43210"  # recovered by grounding
    assert detail["parsed_data"]["skills"]["technical"] == ["Python", "FastAPI", "PostgreSQL"]


def test_list_returns_only_summaries(api: Api) -> None:
    resume_id = api.upload(make_pdf()).json()["id"]
    items = api.client.get("/api/v1/resumes").json()
    assert [item["id"] for item in items] == [resume_id]
    assert "extracted_text" not in items[0]


def test_duplicate_upload_is_rejected(api: Api) -> None:
    pdf = make_pdf()
    assert api.upload(pdf).status_code == 202
    response = api.upload(pdf)
    assert response.status_code == 409
    assert "already been uploaded" in response.json()["detail"]


@pytest.mark.parametrize(
    ("filename", "content", "content_type", "expected"),
    [
        ("resume.docx", b"PK\x03\x04", "application/vnd.openxmlformats", 415),
        ("resume.pdf", b"PK\x03\x04 zip disguised as pdf", "application/pdf", 415),
        ("resume.pdf", b"%PDF-1.7 broken", "application/pdf", 422),
        ("resume.pdf", b"", "application/pdf", 422),
    ],
    ids=["wrong-extension", "fake-pdf", "corrupted", "empty"],
)
def test_invalid_files_are_rejected(api: Api, filename: str, content: bytes, content_type: str, expected: int) -> None:
    assert api.upload(content, filename, content_type).status_code == expected


def test_oversized_file_is_rejected(api: Api) -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(resume_max_file_size_mb=1)
    response = api.upload(b"%PDF-" + b"0" * (1024 * 1024))
    assert response.status_code == 413


def test_user_can_correct_parsed_data(api: Api) -> None:
    resume_id = api.upload(make_pdf()).json()["id"]
    corrected = api.client.get(f"/api/v1/resumes/{resume_id}").json()["parsed_data"]
    corrected["contact"]["full_name"] = "Priya S. Sharma"
    corrected["skills"]["technical"].append("Kubernetes")  # users may add skills the AI missed

    response = api.client.put(f"/api/v1/resumes/{resume_id}/parsed-data", json=corrected)

    assert response.status_code == 200
    body = response.json()
    assert body["is_user_edited"] is True
    assert body["parsed_data"]["contact"]["full_name"] == "Priya S. Sharma"
    assert "Kubernetes" in body["parsed_data"]["skills"]["technical"]


def test_invalid_correction_is_rejected(api: Api) -> None:
    resume_id = api.upload(make_pdf()).json()["id"]
    response = api.client.put(
        f"/api/v1/resumes/{resume_id}/parsed-data", json={"skills": {"technical": "Python"}}
    )
    assert response.status_code == 422


def test_failed_parse_is_recorded_and_can_be_retried(api: Api) -> None:
    api.llm.error = LLMUnavailableError("connection refused")
    resume_id = api.upload(make_pdf()).json()["id"]

    failed = api.client.get(f"/api/v1/resumes/{resume_id}").json()
    assert failed["status"] == "failed"
    assert "Ollama" in failed["error_message"]
    assert "connection refused" not in failed["error_message"]  # no internal details

    api.llm.error = None
    assert api.client.post(f"/api/v1/resumes/{resume_id}/parse").status_code == 202
    retried = api.client.get(f"/api/v1/resumes/{resume_id}").json()
    assert retried["status"] == "parsed"
    assert retried["error_message"] is None


def test_delete_resume(api: Api) -> None:
    resume_id = api.upload(make_pdf()).json()["id"]
    assert api.client.delete(f"/api/v1/resumes/{resume_id}").status_code == 204
    assert api.client.get(f"/api/v1/resumes/{resume_id}").status_code == 404


def test_unknown_and_malformed_ids(api: Api) -> None:
    assert api.client.get(f"/api/v1/resumes/{uuid.uuid4()}").status_code == 404
    assert api.client.get("/api/v1/resumes/not-a-uuid").status_code == 422


def test_users_cannot_access_each_others_resumes(api: Api) -> None:
    resume_id = api.upload(make_pdf()).json()["id"]

    other_user = create_user()
    try:
        app.dependency_overrides[get_current_user] = lambda: other_user
        assert api.client.get(f"/api/v1/resumes/{resume_id}").status_code == 404
        assert api.client.delete(f"/api/v1/resumes/{resume_id}").status_code == 404
        assert api.client.get("/api/v1/resumes").json() == []
    finally:
        delete_user(other_user.id)
