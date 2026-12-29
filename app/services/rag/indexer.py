"""Index the user's documents for RAG: load -> chunk -> embed -> store in pgvector.

Indexing is incremental: only documents without chunks for the current embedding model
are processed. It runs before every question, so new uploads (or documents uploaded while
Ollama was down) are picked up automatically, without changing the upload workflow.
"""

import logging
import uuid
from dataclasses import dataclass

from sqlalchemy import exists, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.db.models.document_chunk import EMBEDDING_DIMENSIONS, DocumentChunk
from app.db.models.job_description import JobDescription
from app.db.models.resume import Resume
from app.schemas.assistant import DocumentType, IndexResult
from app.services.llm.exceptions import LLMModelNotFoundError, LLMResponseError
from app.services.llm.ollama_client import OllamaClient
from app.services.rag.chunking import chunk_text, embedding_text

logger = logging.getLogger(__name__)

EMBED_BATCH_SIZE = 32


@dataclass(frozen=True)
class SourceDocument:
    document_type: DocumentType
    id: uuid.UUID
    text: str


class DocumentIndexer:
    def __init__(self, session: AsyncSession, llm: OllamaClient, settings: Settings) -> None:
        self._session = session
        self._llm = llm
        self._settings = settings

    @property
    def embedding_model(self) -> str:
        if not self._llm.embedding_model:
            raise LLMModelNotFoundError("No embedding model is configured (OLLAMA_EMBEDDING_MODEL).")
        return self._llm.embedding_model

    async def ensure_indexed(self, user_id: uuid.UUID) -> IndexResult:
        """Index every document of the user that is not indexed yet for the current embedding model."""
        documents = await self._unindexed_documents(user_id)
        chunks_created = 0
        for document in documents:
            chunks_created += await self._index_document(user_id, document)
        if documents:
            logger.info("Indexed %d document(s), %d chunk(s) for RAG", len(documents), chunks_created)
        return IndexResult(documents_indexed=len(documents), chunks_created=chunks_created)

    async def _unindexed_documents(self, user_id: uuid.UUID) -> list[SourceDocument]:
        model = self.embedding_model
        resume_indexed = exists().where(DocumentChunk.resume_id == Resume.id, DocumentChunk.embedding_model == model)
        job_indexed = exists().where(
            DocumentChunk.job_description_id == JobDescription.id, DocumentChunk.embedding_model == model
        )
        resumes = await self._session.execute(
            select(Resume.id, Resume.extracted_text).where(Resume.user_id == user_id, ~resume_indexed)
        )
        jobs = await self._session.execute(
            select(JobDescription.id, JobDescription.raw_text).where(JobDescription.user_id == user_id, ~job_indexed)
        )
        return [SourceDocument("resume", id_, text) for id_, text in resumes] + [
            SourceDocument("job_description", id_, text) for id_, text in jobs
        ]

    async def _index_document(self, user_id: uuid.UUID, document: SourceDocument) -> int:
        chunks = chunk_text(
            document.text, chunk_size=self._settings.rag_chunk_size, chunk_overlap=self._settings.rag_chunk_overlap
        )
        if not chunks:
            return 0

        prefix = self._settings.embedding_document_prefix
        texts = [prefix + embedding_text(document.document_type, chunk) for chunk in chunks]
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            vectors += await self._llm.embed(texts[start : start + EMBED_BATCH_SIZE])
        if any(len(v) != EMBEDDING_DIMENSIONS for v in vectors):
            raise LLMResponseError(
                f"The embedding model returned {len(vectors[0])}-dimensional vectors; "
                f"the database stores {EMBEDDING_DIMENSIONS}. Use a {EMBEDDING_DIMENSIONS}-dimension model."
            )

        model = self.embedding_model
        self._session.add_all(
            DocumentChunk(
                user_id=user_id,
                resume_id=document.id if document.document_type == "resume" else None,
                job_description_id=document.id if document.document_type == "job_description" else None,
                chunk_index=chunk.index,
                section=chunk.section[:100] if chunk.section else None,
                content=chunk.content,
                embedding_model=model,
                embedding=vector,
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        )
        try:
            await self._session.commit()
        except IntegrityError:
            # Another request indexed this document at the same time; its chunks are already stored.
            await self._session.rollback()
            logger.info("%s %s was indexed concurrently; skipped", document.document_type, document.id)
            return 0
        return len(chunks)
