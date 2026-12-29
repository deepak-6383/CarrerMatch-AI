"""Use stored match results (Phase 4) as an extra, precise source for the assistant.

A small local LLM is unreliable at comparing a resume with a job: it miscounts years and
overlooks skills. The matching engine computes exactly that, deterministically. When
retrieval brings in a resume and a job that have an up-to-date match, its summary is
added as a source, so answers about gaps, fit and years of experience are grounded in it.
"""

import uuid

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload

from app.db.models.match_result import MatchResult
from app.schemas.match import MatchResultData, SkillMatch
from app.services.rag.retriever import RetrievedChunk

MAX_MATCH_SOURCES = 2


def _skills(items: list[SkillMatch]) -> str:
    return ", ".join(f"{s.skill} ({s.importance})" for s in items) or "none"


def summarize_match(result: MatchResultData) -> str:
    experience = result.experience
    lines = [
        f"Overall match score: {result.overall_score}/100 ({result.rating}).",
        f"Matched skills: {_skills(result.matched_skills)}.",
        f"Partially matched skills: {_skills(result.partial_skills)}.",
        f"Missing skills: {_skills(result.missing_skills)}.",
    ]
    if experience.required_min_years is not None or experience.total_years is not None:
        lines.append(
            "Professional experience (whole career, not per skill): "
            + (
                f"{experience.relevant_years:g} years in roles relevant to this job"
                if experience.relevant_years is not None
                else "relevant years unknown"
            )
            + (f", {experience.total_years:g} years in total" if experience.total_years is not None else "")
            + (f"; the job requires {experience.required_min_years:g}+ years" if experience.required_min_years else "")
            + "."
        )
    lines.append(f"Education: {result.education.explanation}")
    unsupported = [r.requirement for r in result.responsibilities if r.status == "unsupported"]
    if unsupported:
        lines.append("Responsibilities not shown in the resume: " + "; ".join(unsupported) + ".")
    return "\n".join(lines)


async def match_sources(session: AsyncSession, user_id: uuid.UUID, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Up-to-date match analyses for resume/job pairs that both appear in the retrieved chunks."""
    resume_ids = {c.document_id for c in chunks if c.document_type == "resume"}
    job_ids = {c.document_id for c in chunks if c.document_type == "job_description"}
    if not resume_ids or not job_ids:
        return []

    matches = await session.scalars(
        select(MatchResult)
        .options(joinedload(MatchResult.resume), joinedload(MatchResult.job_description))
        .where(
            MatchResult.user_id == user_id,
            MatchResult.resume_id.in_(resume_ids),
            MatchResult.job_description_id.in_(job_ids),
        )
        .order_by(MatchResult.updated_at.desc())
    )
    sources = []
    for match in matches:
        if match.is_stale:  # the documents changed since: the numbers may be wrong
            continue
        try:
            result = MatchResultData.model_validate(match.result)
        except ValidationError:  # stored by an older version of the engine
            continue
        job = " at ".join(filter(None, [match.job_title, match.company_name])) or "job description"
        sources.append(
            RetrievedChunk(
                chunk_id=match.id,
                document_type="match_analysis",
                document_id=match.id,
                document_name=f"Match analysis: {match.resume_filename} vs {job}",
                section="Computed by the CareerMatch matching engine",
                content=summarize_match(result),
                similarity=None,
            )
        )
        if len(sources) == MAX_MATCH_SOURCES:
            break
    return sources
