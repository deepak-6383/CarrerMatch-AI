"""Turn a pasted job description into structured `JobDescriptionData` using the local LLM."""

from typing import Any

from app.schemas.job_description import JobDescriptionData
from app.services.job_description.grounding import ground_job_description
from app.services.llm.ollama_client import OllamaClient
from app.services.llm.structured import extract_structured

SYSTEM_PROMPT = """You are a precise job description analyzer. Extract the job description into the given JSON schema.

Rules:
- Use ONLY information written in the job description. Never invent, guess or embellish.
- If something is not stated, use null or an empty list.
- job_title and company_name: copy exactly as written; null if not mentioned.
- location: city/country and work mode as written (often next to the company name,
  e.g. "Acme - London, UK (Remote)" -> location="London, UK (Remote)").
- experience: min_years/max_years as numbers ("3+ years" -> min_years=3; "3-5 years" -> 3 and 5);
  description = the experience requirement sentence as written.
- mandatory_skills: individual technologies, tools and skills the candidate MUST have
  (sections like "Requirements", "Must have", "Qualifications", or words like "required", "strong").
- preferred_skills: skills that are optional ("Nice to have", "Preferred", "Bonus", "plus").
- Skills are short names such as "Python", "PostgreSQL", "REST APIs", "Communication" - not sentences.
- education_requirements: degree requirements as written.
- responsibilities: one entry per duty, keeping the original wording.
- technical_qualifications: other technical requirements that are statements rather than single skills
  (certifications, "experience designing distributed systems", domain knowledge).
- List each item only once."""

JOB_DESCRIPTION_JSON_SCHEMA: dict[str, Any] = JobDescriptionData.model_json_schema()


class JobDescriptionParser:
    def __init__(self, llm: OllamaClient, *, max_chars: int, num_ctx: int) -> None:
        self._llm = llm
        self._max_chars = max_chars
        self._num_ctx = num_ctx

    async def parse(self, text: str) -> JobDescriptionData:
        data = await extract_structured(
            self._llm,
            text=text,
            output_model=JobDescriptionData,
            json_schema=JOB_DESCRIPTION_JSON_SCHEMA,
            system_prompt=SYSTEM_PROMPT,
            text_label="Job description",
            max_chars=self._max_chars,
            num_ctx=self._num_ctx,
        )
        return ground_job_description(data, text)
