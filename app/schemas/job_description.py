"""Schemas for job descriptions (SOW Module 3).

`JobDescriptionData` is the single definition of an analyzed job description: it is the
JSON schema given to the LLM, the validator for its output and for user corrections.
"""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

from app.db.base import ParseStatus

# Pasted job descriptions shorter than this are almost certainly incomplete.
JD_MIN_CHARS = 100
JD_MAX_CHARS = 20000

_SHORT = 200
_STATEMENT = 1000


class _JobBase(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)


class ExperienceRequirement(_JobBase):
    min_years: float | None = Field(default=None, ge=0, le=50, description="Minimum years required, if stated")
    max_years: float | None = Field(default=None, ge=0, le=50, description="Upper bound of a range, if stated")
    description: str | None = Field(
        default=None, max_length=_STATEMENT, description="The experience requirement as written"
    )

    @model_validator(mode="after")
    def _order_range(self) -> "ExperienceRequirement":
        # A reversed range ("5-3 years") is a harmless mix-up: fix it rather than reject everything.
        if self.min_years is not None and self.max_years is not None and self.max_years < self.min_years:
            self.min_years, self.max_years = self.max_years, self.min_years
        return self


class JobDescriptionData(_JobBase):
    job_title: str | None = Field(default=None, max_length=_SHORT)
    company_name: str | None = Field(default=None, max_length=_SHORT)
    location: str | None = Field(default=None, max_length=_SHORT)
    experience: ExperienceRequirement = Field(default_factory=ExperienceRequirement)
    mandatory_skills: list[str] = Field(
        default_factory=list, max_length=100, description="Skills the job requires (must have)"
    )
    preferred_skills: list[str] = Field(
        default_factory=list, max_length=100, description="Nice-to-have / bonus skills"
    )
    education_requirements: list[str] = Field(default_factory=list, max_length=20)
    responsibilities: list[str] = Field(default_factory=list, max_length=60)
    technical_qualifications: list[str] = Field(
        default_factory=list,
        max_length=60,
        description="Other technical requirements written as statements (certifications, domain or system experience)",
    )


# ---------- API requests ----------


class JobDescriptionCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    text: str = Field(
        min_length=JD_MIN_CHARS,
        max_length=JD_MAX_CHARS,
        description="The full job description, pasted as plain text",
    )
    source_url: HttpUrl | None = Field(
        default=None, description="Where the job was found (stored for reference, never fetched)"
    )


# ---------- API responses ----------


class JobDescriptionSummary(BaseModel):
    """Compact representation for lists. Title and company come from the AI analysis."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    status: ParseStatus
    job_title: str | None
    company_name: str | None
    source_url: str | None
    is_user_edited: bool
    created_at: datetime
    updated_at: datetime


class JobDescriptionDetail(JobDescriptionSummary):
    error_message: str | None
    parsed_at: datetime | None
    raw_text: str
    parsed_data: JobDescriptionData | None
