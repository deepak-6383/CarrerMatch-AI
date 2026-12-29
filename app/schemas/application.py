"""Schemas for the Job Application Tracker (SOW Module 8).

The same models validate REST requests and MCP tool inputs, so both entry points
enforce exactly the same rules.
"""

import uuid
from datetime import date, datetime, timedelta

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator, model_validator

from app.db.models.job_application import ApplicationStatus

NAME_MAX = 200
NOTES_MAX = 5000
EVENT_NOTE_MAX = 500


def _not_in_future(value: date | None) -> date | None:
    # One day of tolerance: the user's "today" can be ahead of the server's (time zones).
    if value is not None and value > date.today() + timedelta(days=1):
        raise ValueError("applied_on cannot be in the future")
    return value


class _Input(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")


class ApplicationCreate(_Input):
    job_description_id: uuid.UUID | None = Field(
        default=None, description="Link to an analyzed job description; company and title are taken from it"
    )
    resume_id: uuid.UUID | None = Field(default=None, description="The resume used for this application")
    company_name: str | None = Field(
        default=None, min_length=1, max_length=NAME_MAX, description="Required if no job_description_id is given"
    )
    job_title: str | None = Field(
        default=None, min_length=1, max_length=NAME_MAX, description="Required if no job_description_id is given"
    )
    status: ApplicationStatus = ApplicationStatus.SAVED
    applied_on: date | None = Field(default=None, description="Defaults to today when status is beyond 'saved'")
    follow_up_on: date | None = Field(default=None, description="When to check back with the employer")
    job_url: HttpUrl | None = Field(default=None, description="Posting URL (stored for reference, never fetched)")
    notes: str | None = Field(default=None, max_length=NOTES_MAX)

    _check_applied_on = field_validator("applied_on")(_not_in_future)

    @model_validator(mode="after")
    def _needs_job(self) -> "ApplicationCreate":
        if self.job_description_id is None and not (self.company_name and self.job_title):
            raise ValueError("Provide job_description_id, or both company_name and job_title")
        return self


class ApplicationUpdate(_Input):
    """Partial update: only the fields sent are changed; send null to clear an optional field.

    The status is changed through the separate status endpoint, which checks the transition
    and records it in the history.
    """

    resume_id: uuid.UUID | None = None
    company_name: str | None = Field(default=None, min_length=1, max_length=NAME_MAX)
    job_title: str | None = Field(default=None, min_length=1, max_length=NAME_MAX)
    applied_on: date | None = None
    follow_up_on: date | None = None
    job_url: HttpUrl | None = None
    notes: str | None = Field(default=None, max_length=NOTES_MAX)

    _check_applied_on = field_validator("applied_on")(_not_in_future)

    @model_validator(mode="after")
    def _required_fields_not_cleared(self) -> "ApplicationUpdate":
        for name in ("company_name", "job_title"):
            if name in self.model_fields_set and getattr(self, name) is None:
                raise ValueError(f"{name} cannot be empty")
        if not self.model_fields_set:
            raise ValueError("Send at least one field to update")
        return self


class StatusChange(_Input):
    status: ApplicationStatus
    note: str | None = Field(default=None, max_length=EVENT_NOTE_MAX, description="e.g. 'Phone screen booked'")


# ---------- responses ----------


class StatusEventOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    from_status: ApplicationStatus | None
    to_status: ApplicationStatus
    note: str | None
    created_at: datetime


class ApplicationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    job_description_id: uuid.UUID | None
    resume_id: uuid.UUID | None
    company_name: str
    job_title: str
    status: ApplicationStatus
    allowed_next_statuses: list[ApplicationStatus]
    applied_on: date | None
    follow_up_on: date | None
    job_url: str | None
    notes: str | None
    created_at: datetime
    updated_at: datetime


class ApplicationDetail(ApplicationOut):
    events: list[StatusEventOut]
