"""Hybrid retrieval over the user's document chunks.

Two rankings are combined with Reciprocal Rank Fusion (RRF):
- vector search (pgvector cosine distance): finds chunks with similar *meaning*;
- keyword search (PostgreSQL full-text search): finds chunks with the *exact terms*,
  including section names ("education" -> the Education section).
Calibration showed vector search alone often ranks the right section below a merely
related one, so neither ranking is used on its own.

Search is exact (no approximate index): a user has at most a few thousand chunks, which
PostgreSQL scans in milliseconds after filtering by user. Add an HNSW index if that changes.
"""

import re
import uuid
from dataclasses import dataclass

from sqlalchemy import ColumnElement, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.document_chunk import DocumentChunk
from app.db.models.job_description import JobDescription
from app.db.models.resume import Resume
from app.schemas.assistant import SourceType

CANDIDATES_PER_RANKING = 20
RRF_K = 60  # standard RRF constant: dampens the influence of exact rank positions
_WORD = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: uuid.UUID
    document_type: SourceType
    document_id: uuid.UUID
    document_name: str
    section: str | None
    content: str
    similarity: float | None


def keyword_query(question: str) -> str | None:
    """An OR full-text query of the question's words (stop words are dropped by PostgreSQL).
    Only [a-z0-9] tokens are used, so user input cannot inject tsquery syntax."""
    words = list(dict.fromkeys(w for w in _WORD.findall(question.lower()) if len(w) >= 2))
    return " | ".join(words) if words else None


def fuse_rankings(*rankings: list[uuid.UUID], k: int = RRF_K) -> list[uuid.UUID]:
    """Reciprocal Rank Fusion: score = sum over rankings of 1 / (k + rank)."""
    scores: dict[uuid.UUID, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda chunk_id: scores[chunk_id], reverse=True)


async def retrieve(
    session: AsyncSession,
    *,
    user_id: uuid.UUID,
    question: str,
    question_vector: list[float],
    embedding_model: str,
    top_k: int,
    resume_id: uuid.UUID | None = None,
    job_description_id: uuid.UUID | None = None,
) -> list[RetrievedChunk]:
    """The `top_k` most relevant chunks of the user's documents, best first."""
    scope: list[ColumnElement[bool]] = [
        DocumentChunk.user_id == user_id,
        DocumentChunk.embedding_model == embedding_model,
    ]
    selected = [
        DocumentChunk.resume_id == resume_id if resume_id else None,
        DocumentChunk.job_description_id == job_description_id if job_description_id else None,
    ]
    if any(c is not None for c in selected):
        scope.append(or_(*(c for c in selected if c is not None)))

    distance = DocumentChunk.embedding.cosine_distance(question_vector)
    vector_ranking = list(
        await session.scalars(select(DocumentChunk.id).where(*scope).order_by(distance).limit(CANDIDATES_PER_RANKING))
    )

    keyword_ranking: list[uuid.UUID] = []
    if query_text := keyword_query(question):
        tsquery = func.to_tsquery("english", query_text)
        keyword_ranking = list(
            await session.scalars(
                select(DocumentChunk.id)
                .where(*scope, DocumentChunk.search_vector.op("@@")(tsquery))
                .order_by(func.ts_rank_cd(DocumentChunk.search_vector, tsquery).desc())
                .limit(CANDIDATES_PER_RANKING)
            )
        )

    best_ids = fuse_rankings(vector_ranking, keyword_ranking)[:top_k]
    if not best_ids:
        return []

    rows = await session.execute(
        select(
            DocumentChunk.id,
            DocumentChunk.resume_id,
            DocumentChunk.job_description_id,
            DocumentChunk.section,
            DocumentChunk.content,
            (1 - distance).label("similarity"),
            Resume.original_filename,
            JobDescription.parsed_data["job_title"].astext,
            JobDescription.parsed_data["company_name"].astext,
        )
        .outerjoin(Resume, Resume.id == DocumentChunk.resume_id)
        .outerjoin(JobDescription, JobDescription.id == DocumentChunk.job_description_id)
        .where(DocumentChunk.id.in_(best_ids))
    )
    by_id: dict[uuid.UUID, RetrievedChunk] = {}
    for chunk_id, resume_ref, job_ref, section, content, similarity, filename, title, company in rows:
        if resume_ref is not None:
            document_type: SourceType = "resume"
            document_id, name = resume_ref, f"Resume: {filename}"
        else:
            document_type, document_id = "job_description", job_ref
            name = "Job: " + (" at ".join(filter(None, [title, company])) or "untitled job description")
        by_id[chunk_id] = RetrievedChunk(
            chunk_id=chunk_id,
            document_type=document_type,
            document_id=document_id,
            document_name=name,
            section=section,
            content=content,
            similarity=round(float(similarity), 3),
        )
    return [by_id[chunk_id] for chunk_id in best_ids if chunk_id in by_id]
