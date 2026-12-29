"""Schemas for the main dashboard and analytics (SOW Module 10). Everything here is computed from stored data, no AI."""

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class LatestResume(BaseModel):
    id: uuid.UUID
    filename: str
    status: str
    uploaded_at: datetime
    quality_score: int | None = Field(description="Score of the latest resume analysis (Module 2), if analyzed")
    quality_is_stale: bool


class ResumeOverview(BaseModel):
    total: int
    analyzed: int = Field(description="Resumes the AI has parsed")
    latest: LatestResume | None


class JobOverview(BaseModel):
    total: int
    analyzed: int = Field(description="Job descriptions the AI has parsed")


class MatchBrief(BaseModel):
    id: uuid.UUID
    job_title: str | None
    company_name: str | None
    resume_filename: str
    overall_score: int
    rating: str
    updated_at: datetime


class MatchOverview(BaseModel):
    total: int
    average_score: int | None
    best: MatchBrief | None
    recent: list[MatchBrief]
    by_rating: dict[str, int] = Field(description="Number of matches per rating: excellent, good, fair, low")


class ApplicationOverview(BaseModel):
    total: int
    by_status: dict[str, int] = Field(description="Current status counts (every status is present)")
    saved: int
    applied: int = Field(description="Applications that were ever submitted (reached 'applied' or later)")
    interview_opportunities: int = Field(description="Applications that ever reached 'interviewing' or later")
    accepted: int
    rejected: int
    active: int = Field(description="Currently applied, interviewing or offer")


class SkillGap(BaseModel):
    skill: str
    job_count: int = Field(description="How many matched jobs require this skill")
    jobs: list[str] = Field(description="Up to 3 of those jobs")


class SkillGapOverview(BaseModel):
    resume_filename: str | None = Field(description="The resume the gaps are for (the latest parsed one)")
    jobs_compared: int
    gaps: list[SkillGap] = Field(description="Missing mandatory skills, most common first")


class InterviewOverview(BaseModel):
    total: int
    answered_questions: int
    average_score: int | None


ActivityKind = Literal[
    "resume_uploaded", "resume_analyzed", "job_added", "match_computed", "application_status", "interview_started"
]


class Activity(BaseModel):
    kind: ActivityKind
    title: str
    detail: str | None
    at: datetime
    link: str = Field(description="Frontend path of the item")


class DashboardData(BaseModel):
    resumes: ResumeOverview
    jobs: JobOverview
    matches: MatchOverview
    applications: ApplicationOverview
    skill_gaps: SkillGapOverview
    interviews: InterviewOverview
    recent_activity: list[Activity]
