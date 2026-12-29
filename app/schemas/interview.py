"""Schemas for the AI Interview Preparation Assistant (SOW Module 9).

Questions and model answers are written by the LLM and verified against the resume.
Answers are judged by the LLM per criterion; the score is computed from those judgements
in code, so it is consistent and explainable.
"""

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

QuestionCategory = Literal["technical", "job_specific", "project", "hr"]
CriterionStatus = Literal["met", "partially_met", "not_met"]
AnswerRating = Literal["strong", "good", "needs_work", "weak"]
InterviewStatus = Literal["generating", "ready", "failed"]
Priority = Literal["high", "medium", "low"]

CATEGORY_LABELS: dict[str, str] = {
    "technical": "Technical",
    "job_specific": "Job-specific",
    "project": "Project",
    "hr": "HR / behavioural",
}

# ---------- stored on each question ----------


class CriterionResult(BaseModel):
    criterion: str
    status: CriterionStatus
    feedback: str
    answer_quote: str | None = Field(description="The part of the answer this judgement is based on (verified)")


class AnswerEvaluation(BaseModel):
    score: int = Field(ge=0, le=100, description="Computed from the criteria: met = 1, partially met = 0.5")
    rating: AnswerRating
    criteria: list[CriterionResult]
    strengths: list[str]
    improvements: list[str]
    model: str
    warnings: list[str]


# ---------- API ----------


class InterviewCreate(BaseModel):
    resume_id: uuid.UUID
    job_description_id: uuid.UUID | None = Field(
        default=None, description="Optional: adds job-specific questions and the job's skill gaps"
    )
    question_count: int = Field(default=6, ge=3, le=10)


class AnswerSubmit(BaseModel):
    answer: str = Field(min_length=1, max_length=5000)

    @field_validator("answer")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.strip()
        if len(value.split()) < 3:
            raise ValueError("Write at least a few words so the answer can be evaluated.")
        return value


class InterviewQuestionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    position: int
    category: QuestionCategory
    question: str
    focus: str = Field(description="The skill or topic the question tests")
    resume_evidence: str | None = Field(description="The resume text the question is based on (verified)")
    suggested_answer: str | None = Field(description="Model answer built from the resume; null if it failed verification")
    criteria: list[str] = Field(description="What a strong answer covers; answers are judged against these")
    answer: str | None
    answered_at: datetime | None
    evaluation: AnswerEvaluation | None


class PrepTopic(BaseModel):
    topic: str
    reason: str
    priority: Priority
    source: Literal["answer", "skill_gap"]


class InterviewSummary(BaseModel):
    id: uuid.UUID
    resume_id: uuid.UUID
    job_description_id: uuid.UUID | None
    resume_filename: str
    job_title: str | None
    company_name: str | None
    status: InterviewStatus
    error_message: str | None
    question_count: int
    answered_count: int
    average_score: int | None = Field(description="Average score of the evaluated answers")
    created_at: datetime
    updated_at: datetime


class InterviewDetail(InterviewSummary):
    model: str | None
    skill_gaps: list[str] = Field(description="Mandatory job skills not found in the resume")
    warnings: list[str]
    questions: list[InterviewQuestionOut]
    prep_topics: list[PrepTopic] = Field(description="Topics that need more preparation, most important first")


# ---------- LLM output (validated, then verified in code) ----------
# Lists have no max_length: one extra item must not reject the whole output; they are truncated in code.


class LLMQuestion(BaseModel):
    question: str = Field(max_length=800)
    focus: str = Field(max_length=200, description="Skill or topic tested, 1-4 words")
    project: str = Field(default="", max_length=300, description="Project name exactly as in the resume, or empty")
    resume_evidence: str = Field(default="", max_length=800, description="Short phrase copied exactly from the resume, or empty")
    suggested_answer: str = Field(max_length=3000)
    criteria: list[str]


class LLMQuestionSet(BaseModel):
    questions: list[LLMQuestion]


class LLMCriterionResult(BaseModel):
    criterion_number: int
    status: CriterionStatus
    feedback: str = Field(max_length=600)
    answer_quote: str = Field(default="", max_length=800, description="Words copied exactly from the answer, or empty")


class LLMEvaluation(BaseModel):
    criteria: list[LLMCriterionResult]
    strengths: list[str]
    improvements: list[str]
