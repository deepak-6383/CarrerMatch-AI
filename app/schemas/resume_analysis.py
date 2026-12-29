"""Schemas for the AI Resume Analyzer (SOW Module 2).

The report has two parts:
  * rule-based findings (completeness, weak descriptions, missing metrics, ...) that produce
    the score: exact, repeatable and explainable;
  * AI suggestions (better summary, rewritten bullet points) written by the LLM and verified
    against the resume before they are shown.
"""

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Importance = Literal["required", "recommended", "optional"]
Priority = Literal["high", "medium", "low"]
BulletIssueType = Literal["weak_opening", "too_short", "too_long", "no_metric"]
Rating = Literal["excellent", "good", "fair", "needs_work"]


class SectionCheck(BaseModel):
    key: str
    label: str
    importance: Importance
    present: bool
    tip: str | None = None


class AnalysisComponent(BaseModel):
    key: Literal["completeness", "descriptions", "achievements", "experience", "skills", "projects"]
    label: str
    weight: int = Field(description="Points this component contributes to the 100-point total")
    score: float | None = Field(description="0-100, or null if it does not apply to this resume")
    explanation: str


class BulletIssue(BaseModel):
    role: str = Field(description="The role the bullet point belongs to")
    text: str
    issues: list[BulletIssueType]


class ExperienceOverview(BaseModel):
    role_count: int
    total_years: float | None
    roles_without_dates: list[str]
    roles_with_few_bullets: list[str]
    total_bullets: int
    quantified_bullets: int


class ProjectReview(BaseModel):
    name: str
    issues: list[str]


class AnalysisRecommendation(BaseModel):
    priority: Priority
    category: Literal["sections", "descriptions", "achievements", "experience", "skills", "projects", "summary"]
    message: str


class BulletRewrite(BaseModel):
    original: str
    improved: str
    reason: str


class ProjectSuggestion(BaseModel):
    project: str
    suggestion: str


class AIReview(BaseModel):
    suggested_summary: str | None
    strengths: list[str]
    bullet_rewrites: list[BulletRewrite]
    project_suggestions: list[ProjectSuggestion]


class ResumeAnalysisData(BaseModel):
    overall_score: int = Field(ge=0, le=100)
    rating: Rating
    summary: str
    components: list[AnalysisComponent]
    sections: list[SectionCheck]
    missing_sections: list[str]
    technical_skills: list[str]
    soft_skills: list[str]
    experience: ExperienceOverview
    bullet_issues: list[BulletIssue]
    projects: list[ProjectReview]
    recommendations: list[AnalysisRecommendation]
    ai_review: AIReview | None = Field(description="Null if the AI model was unavailable")
    warnings: list[str]


class ResumeAnalysisOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    resume_id: uuid.UUID
    overall_score: int
    model: str | None = Field(description="LLM that wrote the suggestions; null if they are unavailable")
    is_stale: bool = Field(description="True if the resume changed after this analysis")
    created_at: datetime
    updated_at: datetime
    result: ResumeAnalysisData


# ---------- LLM output (validated, then verified against the resume) ----------

_TEXT = 400


class LLMBulletRewrite(BaseModel):
    original: str = Field(max_length=1000, description="A bullet point copied exactly from the resume")
    improved: str = Field(max_length=_TEXT, description="Stronger version; unknown numbers as placeholders like [X%]")
    reason: str = Field(max_length=200)


class LLMProjectSuggestion(BaseModel):
    project: str = Field(max_length=200, description="Project name exactly as in the resume")
    suggestion: str = Field(max_length=_TEXT)


class LLMResumeReview(BaseModel):
    suggested_summary: str = Field(max_length=800)
    strengths: list[str]  # lists are truncated after validation, so one extra item is not an error
    bullet_rewrites: list[LLMBulletRewrite]
    project_suggestions: list[LLMProjectSuggestion]
