"""The planner: the LLM turns the user's message into a structured AgentPlan.

This is the only decision the LLM makes in the agent. It picks one of a fixed set of
intents and copies out the words the user used to refer to documents; everything after
that (finding documents, computing scores, deleting) is deterministic code.
"""

from typing import Any

from app.schemas.agent import AgentPlan
from app.services.llm.ollama_client import OllamaClient
from app.services.llm.structured import generate_structured

SYSTEM_PROMPT = """You are the planner of CareerMatch AI, a career assistant. Classify the user's latest
message into exactly one intent and extract how they referred to documents.

Intents:
- list_documents: they want to see which resumes / job descriptions they have uploaded.
- ask_documents: a question to answer from their resumes or saved job descriptions
  (e.g. "What experience do I have with Python?", "What does the Nimbus job require?").
- match_job: score or compare a resume against ONE specific job ("How well do I match the Nimbus job?").
- find_best_job: which of their saved jobs fits them best / rank the jobs. No improvement advice asked.
- improve_for_job: what to improve or learn for ONE specific job, or what skills they are missing for it.
- career_plan: BOTH which job fits best AND what to improve for it, in one request.
- progress_summary: an overview of their job search: statistics, application counts, average
  match score, interview practice scores, skill gaps ("How is my job search going?").
- delete_resume: remove one of their resumes.
- delete_job_description: remove one of their saved job descriptions.
- help: they ask what you can do, or just greet you.
- unsupported: anything else (general knowledge, writing poems, weather, unrelated tasks).

References:
- resume_reference: the exact words used for a resume ("my latest resume", "the data science CV"),
  or null if no resume was mentioned.
- job_reference: the exact words used for a job ("the Nimbus job", "the Google backend role"),
  or null if no specific job was mentioned.
- If the message refers to an earlier message ("that job", "it"), use the conversation to find
  the words that were used for it.

Examples:
"what have I uploaded so far?" -> list_documents
"Which of my jobs am I best suited for?" -> find_best_job
"Which job should I apply to and what should I work on?" -> career_plan
"How do I compare to the Nimbus Fintech job?" -> match_job, job_reference="the Nimbus Fintech job"
"What skills am I missing for the Nimbus job?" -> improve_for_job, job_reference="the Nimbus job"
"Delete my old resume" -> delete_resume, resume_reference="my old resume"
"Remove the Acme job" -> delete_job_description, job_reference="the Acme job"
"Do I have AWS experience?" -> ask_documents
"How is my job search going?" -> progress_summary
"How many jobs have I applied to?" -> progress_summary
"Write me a poem" -> unsupported"""

AGENT_PLAN_SCHEMA: dict[str, Any] = AgentPlan.model_json_schema()


def build_prompt(message: str, history: list[tuple[str, str]]) -> str:
    lines = []
    if history:
        lines.append("Conversation so far:")
        lines += [f"{role}: {content[:500]}" for role, content in history]
        lines.append("")
    lines.append(f"Latest user message: {message}")
    return "\n".join(lines)


class Planner:
    def __init__(self, llm: OllamaClient, *, num_ctx: int) -> None:
        self._llm = llm
        self._num_ctx = num_ctx

    async def plan(self, message: str, history: list[tuple[str, str]]) -> AgentPlan:
        return await generate_structured(
            self._llm,
            prompt=build_prompt(message, history),
            system_prompt=SYSTEM_PROMPT,
            output_model=AgentPlan,
            json_schema=AGENT_PLAN_SCHEMA,
            num_ctx=self._num_ctx,
            label="Agent plan",
        )
