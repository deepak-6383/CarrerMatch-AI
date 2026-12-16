"""Turn raw resume text into structured `ResumeData` using the local LLM."""

from typing import Any

from app.schemas.resume import ResumeData
from app.services.llm.ollama_client import OllamaClient
from app.services.llm.structured import extract_structured
from app.services.resume.grounding import ground_resume_data

SYSTEM_PROMPT = """You are a precise resume parser. Extract the resume into the given JSON schema.

Rules:
- Use ONLY information written in the resume text. Never invent, guess or embellish.
- If something is not in the resume, use null or an empty list.
- Copy names, job titles, companies, institutions, dates and URLs exactly as written.
- skills.technical: programming languages, frameworks, libraries, databases, cloud/DevOps tools
  and technical methods mentioned anywhere (skills section, experience and projects).
- skills.soft: interpersonal or professional skills that are stated or clearly demonstrated.
- experience: a heading such as "Software Engineer - Acme Corp, London" means
  job_title="Software Engineer", company="Acme Corp", location="London".
  Every job has a job_title; look for it next to the company name.
- experience[].highlights: one entry per bullet point, keeping the original wording.
- education: "B.Tech in Computer Science" means degree="B.Tech", field_of_study="Computer Science".
- projects[].technologies: every tool or technology named in that project's description.
- List each item only once."""

# Generated once from the Pydantic model; Ollama uses it to constrain the output to valid JSON.
RESUME_JSON_SCHEMA: dict[str, Any] = ResumeData.model_json_schema()


class ResumeParser:
    def __init__(self, llm: OllamaClient, *, max_chars: int, num_ctx: int) -> None:
        self._llm = llm
        self._max_chars = max_chars
        self._num_ctx = num_ctx

    async def parse(self, text: str) -> ResumeData:
        data = await extract_structured(
            self._llm,
            text=text,
            output_model=ResumeData,
            json_schema=RESUME_JSON_SCHEMA,
            system_prompt=SYSTEM_PROMPT,
            text_label="Resume text",
            max_chars=self._max_chars,
            num_ctx=self._num_ctx,
        )
        # Grounding uses the full text, so nothing is wrongly removed because of truncation.
        return ground_resume_data(data, text)
