"""Embedding-based similarity between job requirements (queries) and resume evidence (documents).

Thresholds below were calibrated on nomic-embed-text with real resume/job pairs:
  requirement vs supporting resume line  -> 0.76-0.84
  requirement vs unrelated resume line   -> 0.49-0.57
  skill vs synonym (AWS ~ Amazon Web Services) -> 0.52-0.80, overlapping with unrelated
  skill pairs (0.35-0.49), so embeddings are only trusted for skills at very high similarity.
Re-calibrate these if the embedding model changes.
"""

import logging
import math
from dataclasses import dataclass

from app.services.llm.exceptions import LLMError
from app.services.llm.base import LLMClient

logger = logging.getLogger(__name__)



@dataclass(frozen=True)
class SimilarityThresholds:
    """Cut-offs on cosine similarity; values depend on the embedding model (see module docstring)."""

    supported: float = 0.72  # requirement clearly backed by a resume line
    partial: float = 0.65  # requirement partly backed
    skill: float = 0.78  # two skill names treated as the same skill


DEFAULT_THRESHOLDS = SimilarityThresholds()


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


class SemanticIndex:
    """Embeddings for one match computation. `available` is False if embeddings failed."""

    def __init__(
        self,
        queries: dict[str, list[float]],
        documents: dict[str, list[float]],
        thresholds: SimilarityThresholds = DEFAULT_THRESHOLDS,
    ) -> None:
        self.thresholds = thresholds
        self._queries = queries
        self._documents = documents
        self._cache: dict[tuple[str, str], float] = {}  # the engine asks for the same pairs repeatedly

    @property
    def available(self) -> bool:
        return bool(self._queries) and bool(self._documents)

    def similarity(self, query: str, document: str) -> float | None:
        q, d = self._queries.get(query), self._documents.get(document)
        if q is None or d is None:
            return None
        key = (query, document)
        if key not in self._cache:
            self._cache[key] = round(cosine(q, d), 3)
        return self._cache[key]

    def best_match(self, query: str, documents: list[str]) -> tuple[str, float] | None:
        """The most similar document to `query`, with its similarity."""
        scored = [(doc, s) for doc in documents if (s := self.similarity(query, doc)) is not None]
        return max(scored, key=lambda pair: pair[1]) if scored else None

    @classmethod
    def unavailable(cls) -> "SemanticIndex":
        return cls({}, {})


async def build_semantic_index(
    client: LLMClient,
    queries: list[str],
    documents: list[str],
    *,
    query_prefix: str,
    document_prefix: str,
    thresholds: SimilarityThresholds = DEFAULT_THRESHOLDS,
) -> tuple[SemanticIndex, str | None]:
    """Embed all texts in two batched calls. Returns (index, warning); never raises."""
    queries = list(dict.fromkeys(q for q in queries if q))
    documents = list(dict.fromkeys(d for d in documents if d))
    if not queries or not documents:
        return SemanticIndex.unavailable(), None
    try:
        query_vectors = await client.embed([query_prefix + q for q in queries])
        document_vectors = await client.embed([document_prefix + d for d in documents])
    except LLMError as exc:
        logger.warning("Embeddings unavailable, matching without semantic similarity: %s", exc)
        return SemanticIndex.unavailable(), (
            "Semantic similarity was skipped because the embedding model is unavailable; "
            "the score uses the remaining components."
        )
    return (
        SemanticIndex(
            dict(zip(queries, query_vectors, strict=True)),
            dict(zip(documents, document_vectors, strict=True)),
            thresholds,
        ),
        None,
    )
