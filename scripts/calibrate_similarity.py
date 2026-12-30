"""Map the similarity thresholds calibrated on nomic-embed-text onto another embedding model.

Every embedding model has its own similarity scale, so thresholds cannot be copied between models.
This script embeds the same labelled text pairs with the reference model (Ollama nomic-embed-text)
and the target model (Gemini), then maps each threshold linearly so it keeps the same relative
position between "unrelated" and "clearly related" pairs.

Usage (from backend/, with Ollama running and GEMINI_API_KEY in .env or the environment):
    python -m scripts.calibrate_similarity
Prints only similarity statistics and suggested values: never keys or document contents.
"""

import asyncio
import statistics

from app.core.config import Settings
from app.db.models.document_chunk import EMBEDDING_DIMENSIONS
from app.services.llm.gemini_client import GeminiClient
from app.services.llm.ollama_client import OllamaClient
from app.services.matching.semantic import cosine

# (query, document) pairs, as matching uses them: requirement -> resume line.
RELATED = [
    ("Experience building REST APIs with FastAPI", "Built REST APIs in FastAPI for an order management system"),
    ("Strong knowledge of PostgreSQL and query optimisation", "Optimised slow PostgreSQL queries, cutting report time by 60%"),
    ("Experience writing automated tests", "Wrote unit and integration tests with pytest for the payments service"),
    ("Build responsive user interfaces with React", "Developed responsive React components for the customer dashboard"),
    ("Containerise services with Docker", "Packaged the backend services as Docker containers"),
    ("Bachelor's degree in Computer Science", "B.Tech in Computer Science and Engineering"),
]
UNRELATED = [
    ("Experience running Kubernetes clusters in production", "Designed the login page UI in React"),
    ("Experience with Kafka event streaming", "Organised the college coding club events"),
    ("Strong knowledge of AWS cloud services", "Wrote unit tests for the billing module"),
    ("Mobile development with Swift", "Optimised slow PostgreSQL queries"),
    ("Experience building data pipelines with Spark", "Developed responsive React components"),
    ("Bachelor's degree in Mechanical Engineering", "Built REST APIs in FastAPI"),
]
SKILL_SAME = [("AWS", "Amazon Web Services"), ("PostgreSQL", "Postgres"), ("JavaScript", "JS"), ("CI/CD", "Continuous Integration")]
SKILL_DIFFERENT = [("Redis", "React"), ("Docker", "Excel"), ("Kafka", "Figma"), ("Java", "Python"), ("AWS", "Jest")]

# Reference thresholds (nomic-embed-text), as in app.core.config defaults.
REFERENCE = {
    "MATCH_EVIDENCE_SUPPORTED": ("evidence", 0.72),
    "MATCH_EVIDENCE_PARTIAL": ("evidence", 0.65),
    "RAG_MIN_SIMILARITY": ("evidence", 0.48),
    "MATCH_SKILL_SIMILARITY": ("skill", 0.78),
}


async def similarities(client, pairs, query_prefix: str, document_prefix: str) -> list[float]:  # type: ignore[no-untyped-def]
    queries = await client.embed([query_prefix + q for q, _ in pairs])
    documents = await client.embed([document_prefix + d for _, d in pairs])
    return [cosine(q, d) for q, d in zip(queries, documents, strict=True)]


async def anchors(client, query_prefix: str, document_prefix: str) -> dict[str, tuple[float, float]]:  # type: ignore[no-untyped-def]
    """(mean of unrelated, mean of related) per scale."""
    result = {}
    for name, related, unrelated in (("evidence", RELATED, UNRELATED), ("skill", SKILL_SAME, SKILL_DIFFERENT)):
        rel = await similarities(client, related, query_prefix, document_prefix)
        unrel = await similarities(client, unrelated, query_prefix, document_prefix)
        print(f"  {name:8s} related {min(rel):.3f}-{max(rel):.3f} (mean {statistics.mean(rel):.3f}) | "
              f"unrelated {min(unrel):.3f}-{max(unrel):.3f} (mean {statistics.mean(unrel):.3f})")
        result[name] = (statistics.mean(unrel), statistics.mean(rel))
    return result


async def main() -> None:
    settings = Settings()
    if settings.gemini_api_key is None:
        raise SystemExit("Set GEMINI_API_KEY (in .env or the environment) first.")

    ollama = OllamaClient(
        base_url=settings.ollama_base_url, model=settings.ollama_model, request_timeout=120,
        connect_timeout=5, embedding_model=settings.ollama_embedding_model,
    )
    gemini = GeminiClient(
        api_key=settings.gemini_api_key.get_secret_value(), model=settings.gemini_model,
        embedding_model=settings.gemini_embedding_model, embedding_dimensions=EMBEDDING_DIMENSIONS,
        request_timeout=120, connect_timeout=5,
    )
    try:
        print(f"Reference: {settings.ollama_embedding_model}")
        ref = await anchors(ollama, "search_query: ", "search_document: ")
        print(f"Target: {settings.gemini_embedding_model}")
        tgt = await anchors(gemini, "", "")
    finally:
        await ollama.aclose()
        await gemini.aclose()

    print("\nSuggested settings for the deployed backend:")
    for key, (scale, value) in REFERENCE.items():
        (r_lo, r_hi), (t_lo, t_hi) = ref[scale], tgt[scale]
        position = (value - r_lo) / (r_hi - r_lo)  # where the threshold sits between the anchors
        mapped = min(0.99, max(0.0, t_lo + position * (t_hi - t_lo)))
        print(f"  {key}={mapped:.2f}")


if __name__ == "__main__":
    asyncio.run(main())
