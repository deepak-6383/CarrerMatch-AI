"""End-to-end tests for /applications against the real database.

Run with:  python -m pytest -m integration
"""

import uuid
from datetime import date

import pytest
from fastapi.testclient import TestClient

from app.db.models.user import User
from tests.integration.helpers import create_user, delete_user
from tests.integration.test_match_api import _insert_job, _insert_resume

pytestmark = pytest.mark.integration

URL = "/api/v1/applications"


def _create(client: TestClient, **body: object) -> dict:
    response = client.post(URL, json=body)
    assert response.status_code == 201, response.text
    return response.json()


def test_create_from_job_description_copies_company_and_title(client: TestClient, test_user: User) -> None:
    job_id = _insert_job(test_user.id)
    resume_id = _insert_resume(test_user.id)

    created = _create(client, job_description_id=str(job_id), resume_id=str(resume_id), notes="Referred by Sam")

    assert created["job_title"] == "Senior Backend Engineer (Python)"
    assert created["company_name"] == "Nimbus Fintech"
    assert created["status"] == "saved"
    assert created["applied_on"] is None
    assert created["allowed_next_statuses"] == ["applied", "withdrawn"]
    assert [(e["from_status"], e["to_status"]) for e in created["events"]] == [(None, "saved")]


def test_create_without_job_description_and_applied_defaults_date(client: TestClient, test_user: User) -> None:
    created = _create(client, company_name="Globex", job_title="Platform Engineer", status="applied")
    assert created["job_description_id"] is None
    assert created["applied_on"] == date.today().isoformat()


def test_same_job_description_cannot_be_tracked_twice(client: TestClient, test_user: User) -> None:
    job_id = _insert_job(test_user.id)
    _create(client, job_description_id=str(job_id))
    response = client.post(URL, json={"job_description_id": str(job_id)})
    assert response.status_code == 409
    assert "already exists" in response.json()["detail"]


def test_other_users_documents_cannot_be_linked(client: TestClient, test_user: User) -> None:
    other = create_user()
    try:
        other_job, other_resume = _insert_job(other.id), _insert_resume(other.id)
        response = client.post(URL, json={"job_description_id": str(other_job)})
        assert response.status_code == 404
        response = client.post(URL, json={"company_name": "A", "job_title": "B", "resume_id": str(other_resume)})
        assert response.status_code == 404
    finally:
        delete_user(other.id)


def test_status_workflow_records_history(client: TestClient, test_user: User) -> None:
    app_id = _create(client, company_name="Initech", job_title="Data Engineer")["id"]

    for status, note in [("applied", "Sent via website"), ("interviewing", "Phone screen Monday"), ("offer", None)]:
        response = client.post(f"{URL}/{app_id}/status", json={"status": status, "note": note})
        assert response.status_code == 200, response.text

    detail = client.get(f"{URL}/{app_id}").json()
    assert detail["status"] == "offer"
    assert detail["applied_on"] == date.today().isoformat()  # set when it moved to "applied"
    assert [(e["from_status"], e["to_status"]) for e in detail["events"]] == [
        (None, "saved"),
        ("saved", "applied"),
        ("applied", "interviewing"),
        ("interviewing", "offer"),
    ]
    assert detail["events"][2]["note"] == "Phone screen Monday"
    assert detail["allowed_next_statuses"] == ["accepted", "rejected", "withdrawn"]


def test_invalid_status_changes_are_refused(client: TestClient, test_user: User) -> None:
    app_id = _create(client, company_name="Initech", job_title="Data Engineer")["id"]

    response = client.post(f"{URL}/{app_id}/status", json={"status": "offer"})
    assert response.status_code == 409
    assert "Allowed: applied, withdrawn" in response.json()["detail"]

    response = client.post(f"{URL}/{app_id}/status", json={"status": "saved"})
    assert response.status_code == 409
    assert "already 'saved'" in response.json()["detail"]

    assert client.post(f"{URL}/{app_id}/status", json={"status": "withdrawn"}).status_code == 200
    response = client.post(f"{URL}/{app_id}/status", json={"status": "applied"})
    assert response.status_code == 409
    assert "final status" in response.json()["detail"]
    assert len(client.get(f"{URL}/{app_id}").json()["events"]) == 2  # refused changes leave no trace


def test_patch_updates_only_given_fields(client: TestClient, test_user: User) -> None:
    app_id = _create(client, company_name="Umbrella", job_title="QA Engineer", notes="old")["id"]

    response = client.patch(f"{URL}/{app_id}", json={"follow_up_on": "2027-01-15", "notes": None})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["follow_up_on"] == "2027-01-15"
    assert body["notes"] is None
    assert body["company_name"] == "Umbrella"

    assert client.patch(f"{URL}/{app_id}", json={"status": "offer"}).status_code == 422  # status has its own endpoint
    assert client.patch(f"{URL}/{app_id}", json={}).status_code == 422


def test_list_filters_by_status(client: TestClient, test_user: User) -> None:
    _create(client, company_name="A", job_title="One")
    _create(client, company_name="B", job_title="Two", status="applied")

    assert len(client.get(URL).json()) == 2
    applied = client.get(URL, params={"status": "applied"}).json()
    assert [a["company_name"] for a in applied] == ["B"]
    assert client.get(URL, params={"status": "hired"}).status_code == 422


def test_application_survives_deletion_of_its_job_description(client: TestClient, test_user: User) -> None:
    job_id = _insert_job(test_user.id)
    app_id = _create(client, job_description_id=str(job_id))["id"]

    assert client.delete(f"/api/v1/job-descriptions/{job_id}").status_code == 204

    detail = client.get(f"{URL}/{app_id}").json()
    assert detail["job_description_id"] is None
    assert detail["job_title"] == "Senior Backend Engineer (Python)"  # the copied title is kept


def test_delete_and_not_found(client: TestClient, test_user: User) -> None:
    app_id = _create(client, company_name="A", job_title="B")["id"]
    assert client.delete(f"{URL}/{app_id}").status_code == 204
    assert client.get(f"{URL}/{app_id}").status_code == 404
    assert client.get(f"{URL}/{uuid.uuid4()}").status_code == 404
