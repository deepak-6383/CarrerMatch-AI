"""Live test: the real Ollama model writes interview questions for the sample resume and job,
then evaluates a good and a poor answer.  Every kept question must be grounded, and the good answer
must score higher.

Run with:  python -m pytest -m integration tests/integration/test_interview_live.py
"""

import time

import pytest

from app.core.config import get_settings
from app.schemas.job_description import JobDescriptionData
from app.schemas.resume import ResumeData
from app.services.interview.evaluator import AnswerEvaluator
from app.services.interview.generator import QuestionGenerator
from app.services.llm.exceptions import LLMUnavailableError
from app.services.llm.ollama_client import OllamaClient
from app.services.text_utils import is_quoted_from, unsupported_numbers
from tests.factories import SAMPLE_JOB_DATA, SAMPLE_RESUME_DATA, SAMPLE_RESUME_TEXT

pytestmark = pytest.mark.integration

GOOD_ANSWER = (
    "At Acme Analytics our dashboards were slow, so I owned the database performance work. I used "
    "EXPLAIN ANALYZE to find the slowest PostgreSQL queries, added composite indexes on the columns we "
    "filtered by and rewrote two queries to avoid sequential scans. I measured latency before and after: "
    "it dropped by 40%. The trade-off was slower writes and more storage for the indexes, which was "
    "acceptable because the workload was read-heavy."
)
POOR_ANSWER = "I made the database faster by fixing some queries. It worked well and everyone was happy."


async def test_real_model_questions_and_evaluation() -> None:
    settings = get_settings()
    llm = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        request_timeout=settings.ollama_request_timeout_seconds,
        connect_timeout=settings.ollama_connect_timeout_seconds,
        embedding_model=settings.ollama_embedding_model,
    )
    resume = ResumeData.model_validate(SAMPLE_RESUME_DATA)
    job = JobDescriptionData.model_validate(SAMPLE_JOB_DATA)
    try:
        started = time.perf_counter()
        result = await QuestionGenerator(llm, num_ctx=settings.ollama_num_ctx).generate(
            4, resume, SAMPLE_RESUME_TEXT, job, ["Redis", "CI/CD"]
        )
        print(f"\n{len(result.questions)} questions in {time.perf_counter() - started:.0f}s, "
              f"dropped={result.dropped_questions} answers_removed={result.removed_answers} failed={result.failed_categories}")
        for q in result.questions:
            print(f"[{q.category}] {q.question}\n  focus={q.focus!r} evidence={q.resume_evidence!r}\n  criteria={q.criteria}\n  answer={q.suggested_answer!r}")

        evaluator = AnswerEvaluator(llm, num_ctx=settings.ollama_num_ctx)
        question = "How did you reduce PostgreSQL query latency at Acme Analytics?"
        criteria = ["Explains how the slow queries were found", "Describes the changes made", "States the measured result and trade-offs"]
        started = time.perf_counter()
        good = await evaluator.evaluate(question, criteria, GOOD_ANSWER, SAMPLE_RESUME_TEXT)
        poor = await evaluator.evaluate(question, criteria, POOR_ANSWER, SAMPLE_RESUME_TEXT)
        print(f"evaluations in {time.perf_counter() - started:.0f}s: good={good.score} poor={poor.score}")
        print("good:", [(c.status, c.answer_quote) for c in good.criteria], good.improvements, good.warnings)
        print("poor:", [(c.status, c.feedback) for c in poor.criteria], poor.improvements, poor.warnings)
    except LLMUnavailableError:
        pytest.skip("Ollama is not running")
    finally:
        await llm.aclose()

    assert len(result.questions) >= 3, "most categories should produce a usable question"
    assert {q.category for q in result.questions} >= {"technical", "hr"}
    for q in result.questions:
        assert len(q.criteria) >= 2
        if q.resume_evidence:
            assert is_quoted_from(q.resume_evidence, SAMPLE_RESUME_TEXT)
        if q.suggested_answer:
            assert not unsupported_numbers(q.suggested_answer, SAMPLE_RESUME_TEXT)
    assert good.score > poor.score
    assert good.score >= 60 and poor.score <= 50
