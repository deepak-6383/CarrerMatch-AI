"""The career agent as a LangGraph state graph.

                    ┌──────────────── decision given? ───────────────┐
  START ─► entry ───┤                                                ├─► execute_action / cancel_action ─► respond
                    └─► understand (LLM plan, retried) ─┬─► list_documents ──────────────────────────► respond
                                                        ├─► progress_summary (dashboard stats) ──────► respond
                                                        ├─► ask_documents (RAG) ─────────────────────► respond
                                                        ├─► respond (help / unsupported)
                                                        └─► resolve ─┬─► match_job ─┬─► improvement_plan ─► respond
                                                                     │              └──────────────────────► respond
                                                                     ├─► rank_jobs ─┬─► improvement_plan ─► respond
                                                                     │              └──────────────────────► respond
                                                                     ├─► request_confirmation ─────────────► respond
                                                                     └─► respond (clarification needed)

Nodes only compute and store results in the state; `respond` turns them into the reply.
Consequential actions never run in the same request that proposed them: `request_confirmation`
stores a pending action and the run ends. Only a separate confirmation (with `decision`)
reaches `execute_action`.
"""

import logging
import operator
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import RetryPolicy

from app.core.config import Settings
from app.core.exceptions import AppError, NotFoundError
from app.schemas.agent import AgentPlan, AgentStatus, AgentStep, Intent, PendingAction
from app.schemas.assistant import QUESTION_MIN_CHARS, AssistantAnswer
from app.schemas.dashboard import DashboardData
from app.services.agent import render
from app.services.agent.planner import Planner
from app.services.agent.resolver import Resolution, resolve
from app.services.agent.tools import AgentTools, DocumentInfo, MatchOutcome
from app.services.llm.exceptions import LLMResponseError, LLMTimeoutError

logger = logging.getLogger(__name__)

READ_INTENTS = {Intent.MATCH_JOB, Intent.IMPROVE_FOR_JOB, Intent.FIND_BEST_JOB, Intent.CAREER_PLAN}
NEEDS_ONE_JOB = {Intent.MATCH_JOB, Intent.IMPROVE_FOR_JOB}
RANKING_INTENTS = {Intent.FIND_BEST_JOB, Intent.CAREER_PLAN}
DELETE_INTENTS = {Intent.DELETE_RESUME, Intent.DELETE_JOB}


@dataclass(frozen=True)
class AgentContext:
    """Per-request dependencies, passed to nodes by LangGraph (not stored in the state)."""

    user_id: uuid.UUID
    tools: AgentTools
    planner: Planner
    settings: Settings


class AgentState(TypedDict, total=False):
    # input
    message: str
    history: list[tuple[str, str]]
    explicit_resume_id: uuid.UUID | None
    explicit_job_id: uuid.UUID | None
    # The resume / job the previous reply was about (resolves "that job", "it").
    recent_resume_id: uuid.UUID | None
    recent_job_id: uuid.UUID | None
    decision: bool | None  # set only when the user confirms/cancels a pending action
    pending_action: PendingAction | None
    # working data
    plan: AgentPlan
    resume: DocumentInfo
    job: DocumentInfo
    jobs: list[DocumentInfo]
    skipped_jobs: list[DocumentInfo]
    documents: tuple[list[DocumentInfo], list[DocumentInfo]]
    answer: AssistantAnswer
    outcome: MatchOutcome
    ranking: list[MatchOutcome]
    dashboard: DashboardData
    # output
    status: AgentStatus
    reply: str
    # Reducers: each node's items are appended rather than replacing the list.
    notes: Annotated[list[str], operator.add]
    steps: Annotated[list[AgentStep], operator.add]


def _step(node: str, detail: str) -> list[AgentStep]:
    return [AgentStep(node=node, detail=detail)]


def _failed(node: str, exc: AppError) -> AgentState:
    logger.info("Agent node %s could not complete: %s", node, exc.message)
    return {"status": "failed", "reply": f"I couldn't complete that: {exc.message}", "steps": _step(node, "failed")}


# ---------- routing ----------


def route_entry(state: AgentState) -> str:
    if state.get("decision") is None:
        return "understand"
    return "execute_action" if state["decision"] else "cancel_action"


def route_after_understand(state: AgentState) -> str:
    intent = state["plan"].intent
    if intent == Intent.LIST_DOCUMENTS:
        return "list_documents"
    if intent == Intent.PROGRESS_SUMMARY:
        return "progress_summary"
    if intent == Intent.ASK_DOCUMENTS:
        return "ask_documents"
    if intent in READ_INTENTS or intent in DELETE_INTENTS:
        return "resolve"
    return "respond"  # help / unsupported


def route_after_resolve(state: AgentState) -> str:
    if state.get("status"):  # clarification needed or nothing to work with
        return "respond"
    intent = state["plan"].intent
    if intent in NEEDS_ONE_JOB:
        return "match_job"
    if intent in RANKING_INTENTS:
        return "rank_jobs"
    return "request_confirmation"


def route_to_plan_or_respond(state: AgentState) -> str:
    wants_plan = state["plan"].intent in {Intent.IMPROVE_FOR_JOB, Intent.CAREER_PLAN}
    return "improvement_plan" if wants_plan and not state.get("status") else "respond"


# ---------- nodes ----------


async def understand(state: AgentState, runtime: Runtime[AgentContext]) -> AgentState:
    plan = await runtime.context.planner.plan(state["message"], state.get("history", []))
    refs = ", ".join(f"{k}={v!r}" for k, v in [("resume", plan.resume_reference), ("job", plan.job_reference)] if v)
    return {"plan": plan, "steps": _step("understand", f"intent: {plan.intent.value}" + (f" ({refs})" if refs else ""))}


async def list_documents(state: AgentState, runtime: Runtime[AgentContext]) -> AgentState:
    resumes, jobs = await runtime.context.tools.list_documents(runtime.context.user_id)
    return {"documents": (resumes, jobs), "steps": _step("list_documents", f"{len(resumes)} resume(s), {len(jobs)} job(s)")}


async def progress_summary(state: AgentState, runtime: Runtime[AgentContext]) -> AgentState:
    data = await runtime.context.tools.progress(runtime.context.user_id)
    detail = f"{data.applications.total} application(s), {data.matches.total} match(es), {data.interviews.total} interview(s)"
    return {"dashboard": data, "steps": _step("progress_summary", detail)}


async def ask_documents(state: AgentState, runtime: Runtime[AgentContext]) -> AgentState:
    question = state["message"]
    if len(question) < QUESTION_MIN_CHARS:
        return {"status": "needs_clarification", "reply": "Could you ask your question in a few more words?"}
    try:
        answer = await runtime.context.tools.ask(
            runtime.context.user_id, question, state.get("explicit_resume_id"), state.get("explicit_job_id")
        )
    except AppError as exc:
        return _failed("ask_documents", exc)
    detail = "not enough information" if answer.insufficient_context else f"{len(answer.sources)} source(s) cited"
    return {"answer": answer, "steps": _step("ask_documents", detail)}


async def resolve_documents(state: AgentState, runtime: Runtime[AgentContext]) -> AgentState:
    ctx = runtime.context
    intent = state["plan"].intent
    resumes, jobs = await ctx.tools.list_documents(ctx.user_id)
    update: AgentState = {}
    resolved: list[str] = []

    def stop(resolution: Resolution) -> AgentState:
        status: AgentStatus = "needs_clarification" if resolution.candidates else "failed"
        return {
            "status": status,
            "reply": render.clarification(resolution.problem or "", resolution.candidates),
            "steps": _step("resolve", resolution.problem or "could not resolve"),
        }

    def not_ready(document: DocumentInfo) -> AgentState:
        label = render.STATUS_LABELS.get(document.status, document.status)
        return {
            "status": "failed",
            "reply": f"**{document.name}** can't be used yet: its status is \"{label}\". Try again when it is ready.",
            "steps": _step("resolve", f"{document.name} is {document.status}"),
        }

    if intent != Intent.DELETE_JOB:
        resolution = resolve(
            state["plan"].resume_reference,
            resumes,
            kind_label="resume",
            explicit_id=state.get("explicit_resume_id"),
            recent_id=state.get("recent_resume_id"),
            read_only=intent in READ_INTENTS,
            default_to_latest=intent in READ_INTENTS,
        )
        if resolution.document is None:
            return stop(resolution)
        if intent in READ_INTENTS and not resolution.document.is_parsed:
            return not_ready(resolution.document)
        update["resume"] = resolution.document
        resolved.append(f"resume: {resolution.document.name}")
        if resolution.note:
            update["notes"] = [resolution.note]

    if intent in NEEDS_ONE_JOB or intent == Intent.DELETE_JOB:
        resolution = resolve(
            state["plan"].job_reference,
            jobs,
            kind_label="job description",
            explicit_id=state.get("explicit_job_id"),
            recent_id=state.get("recent_job_id"),
            read_only=intent in READ_INTENTS,
        )
        if resolution.document is None:
            return stop(resolution)
        if intent in READ_INTENTS and not resolution.document.is_parsed:
            return not_ready(resolution.document)
        update["job"] = resolution.document
        resolved.append(f"job: {resolution.document.name}")
        if resolution.note:
            update["notes"] = update.get("notes", []) + [resolution.note]

    if intent in RANKING_INTENTS:
        ready = [j for j in jobs if j.is_parsed][: ctx.settings.agent_max_jobs_to_rank]
        if not ready:
            return {
                "status": "failed",
                "reply": "You need at least one analyzed job description before I can compare jobs. Add one first.",
                "steps": _step("resolve", "no analyzed job descriptions"),
            }
        update["jobs"] = ready
        update["skipped_jobs"] = [j for j in jobs if not j.is_parsed]
        resolved.append(f"{len(ready)} job(s) to compare")

    update["steps"] = _step("resolve", "; ".join(resolved))
    return update


async def match_job(state: AgentState, runtime: Runtime[AgentContext]) -> AgentState:
    ctx = runtime.context
    try:
        outcome = await ctx.tools.match(ctx.user_id, state["resume"].id, state["job"].id)
    except AppError as exc:
        return _failed("match_job", exc)
    return {"outcome": outcome, "steps": _step("match_job", f"score {outcome.overall_score}/100")}


async def rank_jobs(state: AgentState, runtime: Runtime[AgentContext]) -> AgentState:
    ctx = runtime.context
    try:
        ranking = await ctx.tools.rank_jobs(ctx.user_id, state["resume"].id, state["jobs"])
    except AppError as exc:
        return _failed("rank_jobs", exc)
    reused = sum(o.reused_existing for o in ranking)
    detail = f"scored {len(ranking)} job(s) ({reused} up-to-date result(s) reused); best: {ranking[0].job_name}"
    return {"ranking": ranking, "outcome": ranking[0], "steps": _step("rank_jobs", detail)}


async def improvement_plan(state: AgentState) -> AgentState:
    count = len(state["outcome"].recommendations)
    return {"steps": _step("improvement_plan", f"{count} recommendation(s) for {state['outcome'].job_name}")}


async def request_confirmation(state: AgentState, runtime: Runtime[AgentContext]) -> AgentState:
    intent = state["plan"].intent
    target = state["resume"] if intent == Intent.DELETE_RESUME else state["job"]
    kind = "resume" if intent == Intent.DELETE_RESUME else "job description"
    description = f"Permanently delete the {kind} \"{target.name}\" and its match results."
    expires = datetime.now(UTC) + timedelta(minutes=runtime.context.settings.agent_confirmation_ttl_minutes)
    pending = PendingAction(
        action="delete_resume" if intent == Intent.DELETE_RESUME else "delete_job_description",
        target_id=target.id,
        target_name=target.name,
        description=description,
        expires_at=expires,
    )
    reply = (
        f"**Please confirm:** {description}\n\nThis cannot be undone. Nothing has been deleted yet: "
        f"confirm or cancel within {runtime.context.settings.agent_confirmation_ttl_minutes} minutes."
    )
    return {
        "pending_action": pending,
        "status": "awaiting_confirmation",
        "reply": reply,
        "steps": _step("request_confirmation", f"waiting for confirmation to delete {target.name}"),
    }


async def execute_action(state: AgentState, runtime: Runtime[AgentContext]) -> AgentState:
    ctx = runtime.context
    pending = state["pending_action"]
    assert pending is not None  # the service only sends a decision together with a pending action
    try:
        if pending.action == "delete_resume":
            await ctx.tools.delete_resume(ctx.user_id, pending.target_id)
        else:
            await ctx.tools.delete_job_description(ctx.user_id, pending.target_id)
    except NotFoundError:
        return {
            "status": "failed",
            "reply": f"**{pending.target_name}** no longer exists, so there was nothing to delete.",
            "steps": _step("execute_action", "target already gone"),
        }
    return {
        "reply": f"Done: **{pending.target_name}** was deleted.",
        "steps": _step("execute_action", f"deleted {pending.target_name}"),
    }


async def cancel_action(state: AgentState) -> AgentState:
    pending = state["pending_action"]
    name = pending.target_name if pending else "the action"
    return {"reply": f"Cancelled. **{name}** was not deleted.", "steps": _step("cancel_action", "cancelled by user")}


async def respond(state: AgentState) -> AgentState:
    reply = state.get("reply")
    if reply is None:
        intent = state["plan"].intent
        if intent == Intent.LIST_DOCUMENTS:
            reply = render.documents(*state["documents"])
        elif intent == Intent.ASK_DOCUMENTS:
            reply = render.answer(state["answer"])
        elif intent == Intent.PROGRESS_SUMMARY:
            reply = render.progress(state["dashboard"])
        elif intent == Intent.MATCH_JOB:
            reply = render.match(state["outcome"])
        elif intent == Intent.IMPROVE_FOR_JOB:
            reply = render.match(state["outcome"]) + "\n\n" + render.improvement_plan(state["outcome"])
        elif intent == Intent.FIND_BEST_JOB:
            reply = render.ranking(state["ranking"], state.get("skipped_jobs", []))
        elif intent == Intent.CAREER_PLAN:
            reply = render.ranking(state["ranking"], state.get("skipped_jobs", [])) + "\n\n" + render.improvement_plan(
                state["outcome"]
            )
        elif intent == Intent.HELP:
            reply = render.HELP_TEXT
        else:
            reply = render.UNSUPPORTED_TEXT
    notes = state.get("notes", [])
    if notes:
        reply = "\n".join(f"_{note}_" for note in notes) + "\n\n" + reply
    return {"reply": reply, "status": state.get("status") or "completed"}


# ---------- graph ----------


def build_graph() -> CompiledStateGraph:
    graph = StateGraph(AgentState, context_schema=AgentContext)
    # Retry the LLM planner once on a timeout or an invalid structured answer.
    graph.add_node(
        "understand",
        understand,
        retry_policy=RetryPolicy(max_attempts=2, initial_interval=1.0, retry_on=(LLMTimeoutError, LLMResponseError)),
    )
    for name, node in [
        ("list_documents", list_documents),
        ("progress_summary", progress_summary),
        ("ask_documents", ask_documents),
        ("resolve", resolve_documents),
        ("match_job", match_job),
        ("rank_jobs", rank_jobs),
        ("improvement_plan", improvement_plan),
        ("request_confirmation", request_confirmation),
        ("execute_action", execute_action),
        ("cancel_action", cancel_action),
        ("respond", respond),
    ]:
        graph.add_node(name, node)

    graph.add_conditional_edges(START, route_entry, ["understand", "execute_action", "cancel_action"])
    graph.add_conditional_edges(
        "understand", route_after_understand, ["list_documents", "progress_summary", "ask_documents", "resolve", "respond"]
    )
    graph.add_conditional_edges("resolve", route_after_resolve, ["match_job", "rank_jobs", "request_confirmation", "respond"])
    graph.add_conditional_edges("match_job", route_to_plan_or_respond, ["improvement_plan", "respond"])
    graph.add_conditional_edges("rank_jobs", route_to_plan_or_respond, ["improvement_plan", "respond"])
    for name in ["list_documents", "progress_summary", "ask_documents", "improvement_plan", "request_confirmation", "execute_action", "cancel_action"]:
        graph.add_edge(name, "respond")
    graph.add_edge("respond", END)
    return graph.compile()


AGENT_GRAPH = build_graph()


def focus(state: dict[str, Any]) -> dict[str, str]:
    """The resume / job this reply was about, remembered for the next message ("that job")."""
    resume = state.get("resume")
    job = state.get("job")
    outcome = state.get("outcome")
    resume_id = resume.id if resume else (outcome.resume_id if outcome else None)
    job_id = job.id if job else (outcome.job_description_id if outcome else None)
    return {k: str(v) for k, v in [("resume_id", resume_id), ("job_description_id", job_id)] if v}


def result_data(state: dict[str, Any]) -> dict[str, Any]:
    """Structured results behind the reply (JSON-serializable), for the API and the stored message."""
    data: dict[str, Any] = {}
    if "documents" in state:
        resumes, jobs = state["documents"]
        data["resumes"] = [d.model_dump(mode="json") for d in resumes]
        data["job_descriptions"] = [d.model_dump(mode="json") for d in jobs]
    if "dashboard" in state:
        data["dashboard"] = state["dashboard"].model_dump(mode="json")
    if "answer" in state:
        data["answer"] = state["answer"].model_dump(mode="json")
    if "ranking" in state:
        data["ranking"] = [o.model_dump(mode="json") for o in state["ranking"]]
    elif "outcome" in state:
        data["match"] = state["outcome"].model_dump(mode="json")
    return data
