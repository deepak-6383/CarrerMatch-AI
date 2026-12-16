import json
from typing import Any

import pytest
from pydantic import ValidationError

from app.schemas.job_description import JobDescriptionCreate
from app.services.job_description.parser import JOB_DESCRIPTION_JSON_SCHEMA, JobDescriptionParser
from app.services.llm.exceptions import LLMResponseError
from app.services.llm.ollama_client import ChatResult
from tests.factories import SAMPLE_JOB_DESCRIPTION


class RecordingLLM:
    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[dict[str, Any]] = []

    async def chat(self, prompt: str, system: str | None = None, **kwargs: Any) -> ChatResult:
        self.calls.append({"prompt": prompt, "system": system, **kwargs})
        return ChatResult(model="fake", content=self.content, duration_ms=1, prompt_tokens=1, completion_tokens=1)


LLM_OUTPUT = {
    "job_title": "Senior Backend Engineer (Python)",
    "company_name": "Nimbus Fintech",
    "experience": {"min_years": 4, "max_years": 6, "description": "4-6 years of professional experience"},
    "mandatory_skills": ["Python", "FastAPI", "PostgreSQL", "Terraform"],
    "preferred_skills": ["Kubernetes", "AWS"],
    "education_requirements": ["Bachelor's degree in Computer Science or a related field"],
}


async def test_parse_returns_grounded_requirements() -> None:
    llm = RecordingLLM(json.dumps(LLM_OUTPUT))
    data = await JobDescriptionParser(llm, max_chars=12000, num_ctx=8192).parse(SAMPLE_JOB_DESCRIPTION)  # type: ignore[arg-type]

    assert data.company_name == "Nimbus Fintech"
    assert data.mandatory_skills == ["Python", "FastAPI", "PostgreSQL"]  # "Terraform" is not in the text
    assert data.preferred_skills == ["Kubernetes", "AWS"]
    assert data.experience.min_years == 4

    call = llm.calls[0]
    assert call["json_schema"] == JOB_DESCRIPTION_JSON_SCHEMA
    assert call["options"] == {"temperature": 0, "num_ctx": 8192}
    assert call["prompt"].startswith("Job description:")


async def test_invalid_llm_output_raises() -> None:
    parser = JobDescriptionParser(RecordingLLM('{"mandatory_skills": "Python"}'), max_chars=12000, num_ctx=8192)  # type: ignore[arg-type]
    with pytest.raises(LLMResponseError):
        await parser.parse(SAMPLE_JOB_DESCRIPTION)


@pytest.mark.parametrize(
    "payload",
    [
        {"text": "too short"},
        {"text": " " * 500},
        {"text": "x" * 20001},
        {"text": SAMPLE_JOB_DESCRIPTION, "source_url": "not a url"},
    ],
    ids=["short", "whitespace", "too-long", "bad-url"],
)
def test_create_request_validation(payload: dict) -> None:
    with pytest.raises(ValidationError):
        JobDescriptionCreate(**payload)
