"""Schemas for the RAG career assistant (SOW Module 5)."""

import uuid
from typing import Literal

from pydantic import BaseModel, Field, field_validator

QUESTION_MIN_CHARS = 3
QUESTION_MAX_CHARS = 1000

DocumentType = Literal["resume", "job_description"]
# "match_analysis": the stored result of the matching engine (Phase 4) for a resume/job pair.
SourceType = Literal["resume", "job_description", "match_analysis"]


class AskRequest(BaseModel):
    question: str = Field(min_length=QUESTION_MIN_CHARS, max_length=QUESTION_MAX_CHARS)
    # Optional scope: only search these documents. If neither is set, all of the user's documents.
    resume_id: uuid.UUID | None = None
    job_description_id: uuid.UUID | None = None

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        value = " ".join(value.split())
        if len(value) < QUESTION_MIN_CHARS:
            raise ValueError(f"The question must contain at least {QUESTION_MIN_CHARS} characters.")
        return value


class SourceReference(BaseModel):
    ref: int = Field(description="Number used for this source in the answer, e.g. [1]")
    document_type: SourceType
    document_id: uuid.UUID = Field(description="Resume, job description or match id")
    document_name: str = Field(description="Resume file name, job title or the matched pair")
    section: str | None
    excerpt: str = Field(description="The exact text from the document (or the match summary)")
    similarity: float | None = Field(
        description="Semantic similarity between the question and this excerpt (0-1); null for match analyses"
    )


class AssistantAnswer(BaseModel):
    question: str
    answer: str
    insufficient_context: bool = Field(description="True if the documents do not contain the answer")
    sources: list[SourceReference] = Field(description="Excerpts the answer is based on")
    model: str | None = Field(description="LLM that wrote the answer; null if no LLM call was needed")
    embedding_model: str
    warnings: list[str] = Field(default_factory=list)


class IndexResult(BaseModel):
    documents_indexed: int
    chunks_created: int


class LLMAnswer(BaseModel):
    """What the LLM must return (enforced with Ollama structured output)."""

    answer: str = Field(max_length=4000)
    cited_sources: list[int] = Field(default_factory=list, max_length=20)
    insufficient_context: bool
