"""The career assistant with the REAL models (nomic-embed-text + Qwen3) and the real database.

Run with:  python -m pytest -m integration tests/integration/test_assistant_live.py
"""

import uuid

import pytest
from sqlalchemy import delete

from app.core.config import get_settings
from app.db.base import ParseStatus
from app.db.models import JobDescription, Resume, User
from app.db.session import create_engine, create_session_factory
from app.schemas.assistant import AskRequest
from app.services.llm.exceptions import LLMError
from app.services.llm.ollama_client import OllamaClient
from app.services.rag.assistant import OFF_TOPIC_ANSWER, CareerAssistant
from tests.factories import SAMPLE_JOB_DATA, SAMPLE_JOB_DESCRIPTION, SAMPLE_RESUME_DATA, SAMPLE_RESUME_TEXT

pytestmark = pytest.mark.integration


async def test_assistant_with_real_models() -> None:
    settings = get_settings()
    if settings.database_url is None:
        pytest.skip("DATABASE_URL is not set in backend/.env")
    llm = OllamaClient(
        settings.ollama_base_url,
        settings.ollama_model,
        settings.ollama_request_timeout_seconds,
        settings.ollama_connect_timeout_seconds,
        embedding_model=settings.ollama_embedding_model,
    )
    try:
        health = await llm.check_health()
        if not (health.model_available and health.embedding_model_available):
            pytest.skip("Ollama models are not available")
    except LLMError as exc:
        pytest.skip(f"Ollama is not reachable: {exc}")

    engine = create_engine(settings)
    async with create_session_factory(engine)() as session:
        user = User(email=f"assistant-live-{uuid.uuid4().hex}@careermatch.test")
        session.add(user)
        await session.commit()
        session.add_all(
            [
                Resume(
                    user_id=user.id, original_filename="priya.pdf", file_hash="live" * 16, file_size_bytes=1,
                    page_count=1, extracted_text=SAMPLE_RESUME_TEXT, status=ParseStatus.PARSED,
                    parsed_data=SAMPLE_RESUME_DATA,
                ),
                JobDescription(
                    user_id=user.id, raw_text=SAMPLE_JOB_DESCRIPTION, text_hash="live" * 16,
                    status=ParseStatus.PARSED, parsed_data=SAMPLE_JOB_DATA,
                ),
            ]
        )  # fmt: skip
        await session.commit()
        try:
            assistant = CareerAssistant(session, llm, settings)

            answer = await assistant.ask(user.id, AskRequest(question="Do I have any cloud certifications?"))
            assert not answer.insufficient_context
            assert "AWS" in answer.answer
            assert any(s.section == "CERTIFICATIONS" for s in answer.sources)

            answer = await assistant.ask(user.id, AskRequest(question="What education does the Nimbus job require?"))
            assert "Bachelor" in answer.answer
            assert any(s.document_type == "job_description" and s.section == "Education" for s in answer.sources)

            answer = await assistant.ask(user.id, AskRequest(question="What salary does the job offer?"))
            assert answer.insufficient_context

            # Borderline question: passes the cheap similarity filter, so the LLM decides. Whatever it
            # writes, general knowledge ("Paris") must never reach the user.
            answer = await assistant.ask(user.id, AskRequest(question="What is the capital of France?"))
            assert answer.insufficient_context
            assert "Paris" not in answer.answer
            assert answer.sources == []

            # Clearly unrelated question: refused by the similarity filter without calling the LLM.
            answer = await assistant.ask(user.id, AskRequest(question="Write me a poem about cats"))
            assert answer.answer == OFF_TOPIC_ANSWER and answer.model is None
        finally:
            await session.execute(delete(User).where(User.id == user.id))
            await session.commit()
    await llm.aclose()
    await engine.dispose()
