"""Unit tests for the Job Application Tracker: status workflow and input validation."""

import uuid
from datetime import date, timedelta

import pytest
from pydantic import ValidationError

from app.db.models.job_application import ALLOWED_TRANSITIONS, ApplicationStatus, JobApplication
from app.schemas.application import ApplicationCreate, ApplicationUpdate, StatusChange

S = ApplicationStatus


def test_every_status_has_transition_rules() -> None:
    assert set(ALLOWED_TRANSITIONS) == set(ApplicationStatus)


@pytest.mark.parametrize("final", [S.ACCEPTED, S.REJECTED, S.WITHDRAWN])
def test_final_statuses_allow_no_further_changes(final: ApplicationStatus) -> None:
    assert ALLOWED_TRANSITIONS[final] == frozenset()


@pytest.mark.parametrize(
    ("current", "new"),
    [(S.OFFER, S.SAVED), (S.INTERVIEWING, S.APPLIED), (S.SAVED, S.OFFER), (S.SAVED, S.INTERVIEWING)],
)
def test_backwards_or_skipping_moves_are_not_allowed(current: ApplicationStatus, new: ApplicationStatus) -> None:
    assert new not in ALLOWED_TRANSITIONS[current]


def test_no_status_transitions_to_itself() -> None:
    for status, allowed in ALLOWED_TRANSITIONS.items():
        assert status not in allowed


def test_allowed_next_statuses_are_in_workflow_order() -> None:
    application = JobApplication(status=S.APPLIED)
    assert application.allowed_next_statuses == [S.INTERVIEWING, S.OFFER, S.REJECTED, S.WITHDRAWN]


# ---------- create ----------


def test_create_needs_a_job_description_or_company_and_title() -> None:
    with pytest.raises(ValidationError, match="job_description_id, or both company_name and job_title"):
        ApplicationCreate(company_name="Acme")
    assert ApplicationCreate(job_description_id=uuid.uuid4()).company_name is None
    created = ApplicationCreate(company_name="  Acme  ", job_title="Engineer")
    assert created.company_name == "Acme"
    assert created.status == S.SAVED


def test_create_rejects_future_application_date() -> None:
    with pytest.raises(ValidationError, match="future"):
        ApplicationCreate(company_name="Acme", job_title="Engineer", applied_on=date.today() + timedelta(days=5))
    ApplicationCreate(company_name="Acme", job_title="Engineer", applied_on=date.today())


def test_create_rejects_unknown_fields_and_bad_values() -> None:
    with pytest.raises(ValidationError):
        ApplicationCreate(company_name="Acme", job_title="Engineer", salary="1M")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        ApplicationCreate(company_name="Acme", job_title="Engineer", status="hired")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ApplicationCreate(company_name="Acme", job_title="Engineer", job_url="not a url")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ApplicationCreate(company_name="Acme", job_title="Engineer", notes="x" * 5001)


# ---------- update / status ----------


def test_update_needs_at_least_one_field() -> None:
    with pytest.raises(ValidationError, match="at least one field"):
        ApplicationUpdate()


def test_update_can_clear_optional_fields_but_not_required_ones() -> None:
    cleared = ApplicationUpdate(notes=None)
    assert cleared.model_dump(exclude_unset=True) == {"notes": None}
    with pytest.raises(ValidationError, match="company_name cannot be empty"):
        ApplicationUpdate(company_name=None)


def test_status_change_validates_status() -> None:
    assert StatusChange(status="interviewing").status == S.INTERVIEWING  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        StatusChange(status="hired")  # type: ignore[arg-type]
