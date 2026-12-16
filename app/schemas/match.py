"""Schemas for resume-to-job match results (SOW Module 4).

`MatchResultData` is stored as JSON and returned by the API. Every score in it is
accompanied by the evidence it is based on, so results can be explained and checked.
"""

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SkillStatus = Literal["matched", "partial", "missing"]
Importance = Literal["mandatory", "preferred"]
EvidenceStatus = Literal["supported", "partial", "unsupported"]
Priority = Literal["high", "medium", "low"]


class ComponentScore(BaseModel):
    key: Literal["skills", "experience", "semantic", "requirements"]
    label: str
    weight: int = Field(description="Points this component contributes to the 100-point total")
    score: float | None = Field(description="0-100, or null if it could not be evaluated")
    explanation: str


class SkillMatch(BaseModel):
    skill: str = Field(description="The skill as written in the job description")
    importance: Importance
    status: SkillStatus
    resume_evidence: str | None = Field(default=None, description="Where the resume shows this skill")
    related_resume_skill: str | None = Field(default=None, description="For partial matches: the related skill")
    similarity: float | None = None


class RoleRelevance(BaseModel):
    job_title: str | None
    company: str | None
    years: float | None
    is_relevant: bool
    reason: str


class ExperienceMatch(BaseModel):
    required_min_years: float | None
    required_max_years: float | None
    total_years: float | None
    relevant_years: float | None
    meets_requirement: bool | None
    roles: list[RoleRelevance]


class RequirementEvidence(BaseModel):
    requirement: str
    status: EvidenceStatus
    evidence: str | None = None
    evidence_source: str | None = None
    similarity: float | None = None


class EducationMatch(BaseModel):
    status: Literal["met", "partially_met", "not_met", "not_required", "unknown"]
    requirements: list[str]
    required_level: str | None
    candidate_level: str | None
    candidate_degree: str | None
    explanation: str


class ProjectRelevance(BaseModel):
    name: str | None
    matched_skills: list[str]
    similarity: float | None


class Recommendation(BaseModel):
    priority: Priority
    category: Literal["skills", "experience", "responsibilities", "education", "qualifications"]
    message: str
    evidence: str | None = Field(default=None, description="The job description text this is based on")


class MatchResultData(BaseModel):
    overall_score: int = Field(ge=0, le=100)
    rating: Literal["excellent", "good", "fair", "low"]
    summary: str
    components: list[ComponentScore]
    matched_skills: list[SkillMatch]
    partial_skills: list[SkillMatch]
    missing_skills: list[SkillMatch]
    experience: ExperienceMatch
    responsibilities: list[RequirementEvidence]
    qualifications: list[RequirementEvidence]
    education: EducationMatch
    relevant_projects: list[ProjectRelevance]
    recommendations: list[Recommendation]
    semantic_similarity_available: bool
    warnings: list[str]


# ---------- API ----------


class MatchCreate(BaseModel):
    resume_id: uuid.UUID
    job_description_id: uuid.UUID


class MatchSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    resume_id: uuid.UUID
    job_description_id: uuid.UUID
    resume_filename: str
    job_title: str | None
    company_name: str | None
    overall_score: int
    rating: str
    is_stale: bool = Field(description="True if the resume or job description changed after this match was computed")
    created_at: datetime
    updated_at: datetime


class MatchDetail(MatchSummary):
    embedding_model: str | None
    result: MatchResultData
