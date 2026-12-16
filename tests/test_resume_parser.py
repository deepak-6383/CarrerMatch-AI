import json
from typing import Any

import pytest

from app.services.llm.exceptions import LLMResponseError
from app.services.llm.ollama_client import ChatResult
from app.services.resume.parser import RESUME_JSON_SCHEMA, ResumeParser
from tests.factories import SAMPLE_RESUME_TEXT


class RecordingLLM:
    """Fake LLM that returns a fixed answer and records how it was called."""

    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[dict[str, Any]] = []

    async def chat(self, prompt: str, system: str | None = None, **kwargs: Any) -> ChatResult:
        self.calls.append({"prompt": prompt, "system": system, **kwargs})
        return ChatResult(model="fake", content=self.content, duration_ms=1, prompt_tokens=1, completion_tokens=1)


LLM_OUTPUT = {
    "contact": {"full_name": "Priya Sharma", "email": "priya.sharma.dev@example.com"},
    "skills": {"technical": ["Python", "FastAPI", "Kubernetes"], "soft": ["Communication"]},
    "experience": [{"job_title": "Software Engineer", "company": "Acme Analytics Pvt Ltd", "highlights": []}],
}


async def test_parse_returns_grounded_structured_data() -> None:
    llm = RecordingLLM(json.dumps(LLM_OUTPUT))
    parser = ResumeParser(llm, max_chars=12000, num_ctx=8192)  # type: ignore[arg-type]

    data = await parser.parse(SAMPLE_RESUME_TEXT)

    assert data.contact.full_name == "Priya Sharma"
    assert data.skills.technical == ["Python", "FastAPI"]  # "Kubernetes" is not in the resume
    assert data.experience[0].company == "Acme Analytics Pvt Ltd"


async def test_parse_uses_schema_and_deterministic_options() -> None:
    llm = RecordingLLM(json.dumps(LLM_OUTPUT))
    await ResumeParser(llm, max_chars=12000, num_ctx=4096).parse(SAMPLE_RESUME_TEXT)  # type: ignore[arg-type]

    call = llm.calls[0]
    assert call["json_schema"] == RESUME_JSON_SCHEMA
    assert call["options"] == {"temperature": 0, "num_ctx": 4096}
    assert "Never invent" in call["system"]


async def test_long_text_is_truncated_for_the_llm() -> None:
    llm = RecordingLLM(json.dumps(LLM_OUTPUT))
    await ResumeParser(llm, max_chars=1000, num_ctx=8192).parse("Q" * 5000)  # type: ignore[arg-type]
    assert llm.calls[0]["prompt"].count("Q") == 1000


@pytest.mark.parametrize("bad_output", ["not json", '{"skills": {"technical": "Python"}}'])
async def test_invalid_llm_output_raises(bad_output: str) -> None:
    parser = ResumeParser(RecordingLLM(bad_output), max_chars=12000, num_ctx=8192)  # type: ignore[arg-type]
    with pytest.raises(LLMResponseError):
        await parser.parse(SAMPLE_RESUME_TEXT)
