"""The career agent with the REAL planner (Qwen3) and real services.

Run with:  python -m pytest -m integration tests/integration/test_agent_live.py
"""

import uuid

import pytest
from sqlalchemy import delete

from app.core.config import get_settings
from app.db.base import ParseStatus
from app.db.models import JobDescription, Resume, User
from app.db.session import create_engine, create_session_factory
from app.schemas.agent import AgentChatRequest, Intent
from app.services.agent.planner import Planner
from app.services.agent.service import AgentService
from app.services.llm.exceptions import LLMError
from app.services.llm.ollama_client import OllamaClient
from tests.factories import SAMPLE_JOB_DATA, SAMPLE_JOB_DESCRIPTION, SAMPLE_RESUME_DATA, SAMPLE_RESUME_TEXT
from tests.integration.test_agent_api import DATA_ANALYST_JOB

pytestmark = pytest.mark.integration

# Message -> expected intent (and the reference the planner must extract, if any).
PLANNER_CASES = [
    ("What have I uploaded so far?", Intent.LIST_DOCUMENTS, None),
    ("Do I have any experience with AWS?", Intent.ASK_DOCUMENTS, None),
    ("How well does my resume match the Nimbus Fintech job?", Intent.MATCH_JOB, "Nimbus"),
    ("Which of my saved jobs am I the best fit for?", Intent.FIND_BEST_JOB, None),
    ("What skills am I missing for the Nimbus job?", Intent.IMPROVE_FOR_JOB, "Nimbus"),
    ("Which job should I apply for, and what should I work on to get it?", Intent.CAREER_PLAN, None),
    ("Please delete my old resume", Intent.DELETE_RESUME, None),
    ("Remove the Acme data analyst job", Intent.DELETE_JOB, "Acme"),
    ("Hi! What can you do?", Intent.HELP, None),
    ("Write me a poem about the sea", Intent.UNSUPPORTED, None),
]


def _client() -> OllamaClient:
    settings = get_settings()
    return OllamaClient(
        settings.ollama_base_url,
        settings.ollama_model,
        settings.ollama_request_timeout_seconds,
        settings.ollama_connect_timeout_seconds,
        embedding_model=settings.ollama_embedding_model,
    )


async def _skip_unless_ollama(llm: OllamaClient) -> None:
    try:
        health = await llm.check_health()
    except LLMError as exc:
        pytest.skip(f"Ollama is not reachable: {exc}")
    if not (health.model_available and health.embedding_model_available):
        pytest.skip("Ollama models are not available")


async def test_planner_classifies_realistic_messages() -> None:
    llm = _client()
    await _skip_unless_ollama(llm)
    planner = Planner(llm, num_ctx=get_settings().ollama_num_ctx)
    wrong = []
    for message, intent, job_word in PLANNER_CASES:
        plan = await planner.plan(message, [])
        if plan.intent != intent or (job_word and job_word not in (plan.job_reference or "")):
            wrong.append(f"{message!r}: got {plan.intent.value}, job_reference={plan.job_reference!r}")
    await llm.aclose()
    assert not wrong, "\n".join(wrong)


async def test_conversation_end_to_end() -> None:
    settings = get_settings()
    if settings.database_url is None:
        pytest.skip("DATABASE_URL is not set in backend/.env")
    llm = _client()
    await _skip_unless_ollama(llm)
    engine = create_engine(settings)
    async with create_session_factory(engine)() as session:
        user = User(email=f"agent-live-{uuid.uuid4().hex}@careermatch.test")
        session.add(user)
        await session.commit()
        session.add_all(
            [
                Resume(
                    user_id=user.id, original_filename="priya.pdf", file_hash=uuid.uuid4().hex * 2,
                    file_size_bytes=1, page_count=1, extracted_text=SAMPLE_RESUME_TEXT,
                    status=ParseStatus.PARSED, parsed_data=SAMPLE_RESUME_DATA,
                ),
                JobDescription(
                    user_id=user.id, raw_text=SAMPLE_JOB_DESCRIPTION, text_hash=uuid.uuid4().hex * 2,
                    status=ParseStatus.PARSED, parsed_data=SAMPLE_JOB_DATA,
                ),
            ]
        )  # fmt: skip
        await session.commit()
        try:
            session.add(
                JobDescription(
                    user_id=user.id, raw_text=SAMPLE_JOB_DESCRIPTION, text_hash=uuid.uuid4().hex * 2,
                    status=ParseStatus.PARSED, parsed_data=DATA_ANALYST_JOB,
                )
            )  # fmt: skip
            await session.commit()
            service = AgentService(session, llm, settings)

            # 1. Multi-step: rank both jobs, then plan for the best one.
            reply = await service.chat(
                user.id, AgentChatRequest(message="Which job should I apply for and what should I improve?")
            )
            assert reply.status == "completed", reply.reply
            assert reply.intent == Intent.CAREER_PLAN
            assert [s.node for s in reply.steps] == ["understand", "resolve", "rank_jobs", "improvement_plan"]
            assert reply.data["ranking"][0]["job_name"].endswith("Nimbus Fintech")
            assert "Redis" in reply.reply

            # 2. A conversation: "that job" must resolve to the job discussed, not be guessed.
            first = await service.chat(
                user.id, AgentChatRequest(message="How well do I match the Data Analyst job at Acme?", thread_id=reply.thread_id)
            )
            assert first.intent == Intent.MATCH_JOB, first.reply
            assert first.data["match"]["job_name"] == "Data Analyst at Acme Corp"
            follow_up = await service.chat(
                user.id, AgentChatRequest(message="What should I improve for that job?", thread_id=reply.thread_id)
            )
            assert follow_up.intent == Intent.IMPROVE_FOR_JOB, follow_up.reply
            assert follow_up.data["match"]["job_name"] == "Data Analyst at Acme Corp"
            assert "What to improve for Data Analyst at Acme Corp" in follow_up.reply
        finally:
            await session.execute(delete(User).where(User.id == user.id))
            await session.commit()
    await llm.aclose()
    await engine.dispose()
