"""Schemas for resumes.

`ResumeData` is the single definition of a structured resume. It is used to:
  1. generate the JSON schema that constrains the LLM output (Ollama structured outputs),
  2. validate what the LLM returns,
  3. validate user corrections sent to the API.
"""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.db.base import ParseStatus

# Generous limits: they block abuse/garbage without rejecting real resumes.
_SHORT = 200
_MEDIUM = 500
_LONG = 3000


class _ResumeBase(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)


class ContactInfo(_ResumeBase):
    full_name: str | None = Field(default=None, max_length=_SHORT)
    email: str | None = Field(default=None, max_length=320)
    phone: str | None = Field(default=None, max_length=50)
    location: str | None = Field(default=None, max_length=_SHORT)
    links: list[str] = Field(default_factory=list, max_length=10, description="LinkedIn, GitHub, portfolio URLs")


class Skills(_ResumeBase):
    technical: list[str] = Field(default_factory=list, max_length=150, description="Tools, languages, frameworks")
    soft: list[str] = Field(default_factory=list, max_length=50, description="Communication, leadership, ...")


class ExperienceItem(_ResumeBase):
    job_title: str | None = Field(default=None, max_length=_SHORT)
    company: str | None = Field(default=None, max_length=_SHORT)
    location: str | None = Field(default=None, max_length=_SHORT)
    start_date: str | None = Field(default=None, max_length=50, description="As written, e.g. 'Jan 2022'")
    end_date: str | None = Field(default=None, max_length=50, description="As written, or 'Present'")
    highlights: list[str] = Field(default_factory=list, max_length=30, description="Responsibilities/achievements")


class EducationItem(_ResumeBase):
    degree: str | None = Field(default=None, max_length=_SHORT)
    field_of_study: str | None = Field(default=None, max_length=_SHORT)
    institution: str | None = Field(default=None, max_length=_SHORT)
    start_date: str | None = Field(default=None, max_length=50)
    end_date: str | None = Field(default=None, max_length=50)
    grade: str | None = Field(default=None, max_length=50, description="GPA / percentage, if stated")


class ProjectItem(_ResumeBase):
    name: str | None = Field(default=None, max_length=_SHORT)
    description: str | None = Field(default=None, max_length=_LONG)
    technologies: list[str] = Field(default_factory=list, max_length=40)
    url: str | None = Field(default=None, max_length=_MEDIUM)


class CertificationItem(_ResumeBase):
    name: str | None = Field(default=None, max_length=_SHORT)
    issuer: str | None = Field(default=None, max_length=_SHORT)
    date: str | None = Field(default=None, max_length=50)


class ResumeData(_ResumeBase):
    contact: ContactInfo = Field(default_factory=ContactInfo)
    summary: str | None = Field(default=None, max_length=_LONG)
    skills: Skills = Field(default_factory=Skills)
    experience: list[ExperienceItem] = Field(default_factory=list, max_length=40)
    education: list[EducationItem] = Field(default_factory=list, max_length=20)
    projects: list[ProjectItem] = Field(default_factory=list, max_length=40)
    certifications: list[CertificationItem] = Field(default_factory=list, max_length=40)


# ---------- API responses ----------


class ResumeSummary(BaseModel):
    """Compact representation for lists."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    original_filename: str
    status: ParseStatus
    page_count: int
    is_user_edited: bool
    created_at: datetime
    updated_at: datetime


class ResumeDetail(ResumeSummary):
    """Full representation, including extracted text and structured data."""

    file_size_bytes: int
    error_message: str | None
    parsed_at: datetime | None
    extracted_text: str
    parsed_data: ResumeData | None
