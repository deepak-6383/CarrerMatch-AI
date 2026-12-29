"""Unit tests for the career agent: the real LangGraph graph with a fake planner and fake tools."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest

from app.core.config import Settings
from app.core.exceptions import ConflictError, NotFoundError
from app.schemas.agent import AgentPlan, Intent, PendingAction
from app.schemas.dashboard import DashboardData
from app.schemas.match import Recommendation
from app.services.agent.graph import AGENT_GRAPH, AgentContext, result_data
from app.services.agent.resolver import resolve
from app.services.agent.tools import DocumentInfo, MatchOutcome
from app.services.llm.exceptions import LLMTimeoutError, LLMUnavailableError

NOW = datetime(2026, 12, 17, tzinfo=UTC)


def doc(kind: str, name: str, days_old: int = 0, status: str = "parsed") -> DocumentInfo:
    return DocumentInfo(
        id=uuid.uuid4(), kind=kind, name=name, status=status, created_at=NOW - timedelta(days=days_old)  # type: ignore[arg-type]
    )


def outcome(resume: DocumentInfo, job: DocumentInfo, score: int) -> MatchOutcome:
    return MatchOutcome(
        match_id=uuid.uuid4(), resume_id=resume.id, job_description_id=job.id, resume_name=resume.name,
        job_name=job.name, overall_score=score, rating="good", summary=f"Summary for {job.name}.",
        matched_skills=["Python"], missing_mandatory_skills=["Redis"], missing_preferred_skills=["Kubernetes"],
        recommendations=[Recommendation(priority="high", category="skills", message="Add Redis.", evidence="Redis")],
        reused_existing=False,
    )  # fmt: skip


class FakeTools:
    def __init__(self, resumes: list[DocumentInfo], jobs: list[DocumentInfo], scores: dict[str, int] | None = None):
        self.resumes, self.jobs, self.scores = resumes, jobs, scores or {}
        self.calls: list[tuple] = []
        self.dashboard: DashboardData | None = None

    async def list_documents(self, user_id):  # type: ignore[no-untyped-def]
        return self.resumes, self.jobs

    async def match(self, user_id, resume_id, job_id):  # type: ignore[no-untyped-def]
        self.calls.append(("match", resume_id, job_id))
        resume = next(r for r in self.resumes if r.id == resume_id)
        job = next(j for j in self.jobs if j.id == job_id)
        return outcome(resume, job, self.scores.get(job.name, 50))

    async def rank_jobs(self, user_id, resume_id, jobs):  # type: ignore[no-untyped-def]
        self.calls.append(("rank_jobs", resume_id, [j.id for j in jobs]))
        resume = next(r for r in self.resumes if r.id == resume_id)
        results = [outcome(resume, j, self.scores.get(j.name, 50)) for j in jobs]
        return sorted(results, key=lambda o: o.overall_score, reverse=True)

    async def ask(self, user_id, question, resume_id, job_id):  # type: ignore[no-untyped-def]
        raise AssertionError("not used in these tests")

    async def delete_resume(self, user_id, resume_id):  # type: ignore[no-untyped-def]
        self.calls.append(("delete_resume", resume_id))
        if resume_id not in {r.id for r in self.resumes}:
            raise NotFoundError("Resume not found.")

    async def delete_job_description(self, user_id, job_id):  # type: ignore[no-untyped-def]
        self.calls.append(("delete_job_description", job_id))

    async def progress(self, user_id):  # type: ignore[no-untyped-def]
        return self.dashboard


class FakePlanner:
    def __init__(self, *results: AgentPlan | Exception) -> None:
        self.results = list(results)
        self.calls = 0

    async def plan(self, message, history):  # type: ignore[no-untyped-def]
        result = self.results[min(self.calls, len(self.results) - 1)]
        self.calls += 1
        if isinstance(result, Exception):
            raise result
        return result


RESUME = doc("resume", "priya_resume.pdf")
OLD_RESUME = doc("resume", "priya_resume_2023.pdf", days_old=400)
NIMBUS = doc("job_description", "Senior Backend Engineer (Python) at Nimbus Fintech")
ACME = doc("job_description", "Data Engineer at Acme Corp", days_old=3)
ACME_ML = doc("job_description", "ML Engineer at Acme Corp", days_old=5)


async def run(tools: FakeTools, planner: FakePlanner, message: str = "msg", **state):  # type: ignore[no-untyped-def]
    context = AgentContext(user_id=uuid.uuid4(), tools=tools, planner=planner, settings=Settings(_env_file=None))  # type: ignore[arg-type]
    return await AGENT_GRAPH.ainvoke({"message": message, "history": [], "notes": [], "steps": [], **state}, context=context)


def nodes(result) -> list[str]:  # type: ignore[no-untyped-def]
    return [step.node for step in result["steps"]]


# ---------- simple intents ----------


async def test_list_documents() -> None:
    result = await run(FakeTools([RESUME], [NIMBUS]), FakePlanner(AgentPlan(intent=Intent.LIST_DOCUMENTS)))
    assert result["status"] == "completed"
    assert "priya_resume.pdf" in result["reply"] and "Nimbus Fintech" in result["reply"]
    assert nodes(result) == ["understand", "list_documents"]
    assert result_data(result)["resumes"][0]["name"] == "priya_resume.pdf"


def _dashboard(**overrides: object) -> DashboardData:
    values: dict = {
        "resumes": {"total": 1, "analyzed": 1, "latest": {
            "id": str(uuid.uuid4()), "filename": "priya_resume.pdf", "status": "parsed",
            "uploaded_at": "2026-12-18T09:00:00Z", "quality_score": 84, "quality_is_stale": False,
        }},
        "jobs": {"total": 2, "analyzed": 2},
        "matches": {"total": 2, "average_score": 61, "recent": [], "by_rating": {"good": 1, "fair": 1}, "best": {
            "id": str(uuid.uuid4()), "job_title": "Senior Backend Engineer", "company_name": "Nimbus Fintech",
            "resume_filename": "priya_resume.pdf", "overall_score": 72, "rating": "good", "updated_at": "2026-12-18T10:00:00Z",
        }},
        "applications": {"total": 3, "by_status": {}, "saved": 1, "applied": 2, "interview_opportunities": 1,
                         "accepted": 0, "rejected": 1, "active": 1},
        "skill_gaps": {"resume_filename": "priya_resume.pdf", "jobs_compared": 2,
                       "gaps": [{"skill": "Redis", "job_count": 2, "jobs": ["a", "b"]}]},
        "interviews": {"total": 1, "answered_questions": 3, "average_score": 58},
        "recent_activity": [],
    }  # fmt: skip
    return DashboardData.model_validate(values | overrides)


async def test_progress_summary_reports_computed_statistics() -> None:
    tools = FakeTools([RESUME], [NIMBUS])
    tools.dashboard = _dashboard()
    result = await run(tools, FakePlanner(AgentPlan(intent=Intent.PROGRESS_SUMMARY)))
    assert result["status"] == "completed"
    assert nodes(result) == ["understand", "progress_summary"]
    reply = result["reply"]
    assert "quality score **84/100**" in reply and "average score **61/100**" in reply
    assert "best **72/100** (Senior Backend Engineer at Nimbus Fintech)" in reply
    assert "2 applied, 1 reached interviews, 0 accepted, 1 rejected (1 still active)" in reply
    assert "average answer score **58/100**" in reply and "Redis (2 jobs)" in reply
    assert result_data(result)["dashboard"]["applications"]["total"] == 3


async def test_progress_summary_for_a_new_user() -> None:
    tools = FakeTools([], [])
    tools.dashboard = _dashboard(
        resumes={"total": 0, "analyzed": 0, "latest": None},
        jobs={"total": 0, "analyzed": 0},
        applications={"total": 0, "by_status": {}, "saved": 0, "applied": 0, "interview_opportunities": 0, "accepted": 0, "rejected": 0, "active": 0},
    )
    result = await run(tools, FakePlanner(AgentPlan(intent=Intent.PROGRESS_SUMMARY)))
    assert "haven't started yet" in result["reply"]


@pytest.mark.parametrize("intent", [Intent.HELP, Intent.UNSUPPORTED])
async def test_help_and_unsupported_use_no_tools(intent: Intent) -> None:
    tools = FakeTools([RESUME], [NIMBUS])
    result = await run(tools, FakePlanner(AgentPlan(intent=intent)))
    assert "I can" in result["reply"]
    assert tools.calls == []


# ---------- multi-step workflows ----------


async def test_match_resolves_the_named_job() -> None:
    tools = FakeTools([RESUME], [NIMBUS, ACME], scores={NIMBUS.name: 72})
    plan = AgentPlan(intent=Intent.MATCH_JOB, job_reference="the Nimbus job")
    result = await run(tools, FakePlanner(plan))
    assert tools.calls == [("match", RESUME.id, NIMBUS.id)]
    assert "**72/100**" in result["reply"]
    assert nodes(result) == ["understand", "resolve", "match_job"]
    assert result_data(result)["match"]["overall_score"] == 72


async def test_improve_for_job_adds_the_plan() -> None:
    plan = AgentPlan(intent=Intent.IMPROVE_FOR_JOB, job_reference="Nimbus")
    result = await run(FakeTools([RESUME], [NIMBUS, ACME]), FakePlanner(plan))
    assert nodes(result) == ["understand", "resolve", "match_job", "improvement_plan"]
    assert "What to improve for" in result["reply"] and "Add Redis." in result["reply"]


async def test_career_plan_ranks_jobs_then_plans_for_the_best() -> None:
    tools = FakeTools([RESUME], [NIMBUS, ACME], scores={NIMBUS.name: 72, ACME.name: 41})
    result = await run(tools, FakePlanner(AgentPlan(intent=Intent.CAREER_PLAN)))
    assert nodes(result) == ["understand", "resolve", "rank_jobs", "improvement_plan"]
    assert result["outcome"].job_name == NIMBUS.name  # best job chosen for the plan
    assert result["reply"].index("| 1 | Senior Backend Engineer") < result["reply"].index("| 2 | Data Engineer")
    assert f"What to improve for {NIMBUS.name}" in result["reply"]


async def test_ranking_skips_jobs_not_analyzed_yet() -> None:
    pending_job = doc("job_description", "Untitled job description", status="processing")
    tools = FakeTools([RESUME], [pending_job, NIMBUS])
    result = await run(tools, FakePlanner(AgentPlan(intent=Intent.FIND_BEST_JOB)))
    assert tools.calls == [("rank_jobs", RESUME.id, [NIMBUS.id])]
    assert "Not included (not analyzed yet): Untitled job description" in result["reply"]


async def test_ranking_without_analyzed_jobs_fails_clearly() -> None:
    tools = FakeTools([RESUME], [])
    result = await run(tools, FakePlanner(AgentPlan(intent=Intent.FIND_BEST_JOB)))
    assert result["status"] == "failed"
    assert "at least one analyzed job description" in result["reply"]
    assert tools.calls == []


# ---------- resolving references ----------


async def test_ambiguous_job_reference_asks_instead_of_guessing() -> None:
    tools = FakeTools([RESUME], [NIMBUS, ACME, ACME_ML])
    result = await run(tools, FakePlanner(AgentPlan(intent=Intent.MATCH_JOB, job_reference="the Acme job")))
    assert result["status"] == "needs_clarification"
    assert "Data Engineer at Acme Corp" in result["reply"] and "ML Engineer at Acme Corp" in result["reply"]
    assert tools.calls == []


async def test_unknown_job_reference() -> None:
    tools = FakeTools([RESUME], [NIMBUS])
    result = await run(tools, FakePlanner(AgentPlan(intent=Intent.MATCH_JOB, job_reference="the Google job")))
    assert result["status"] == "needs_clarification"
    assert 'couldn\'t find a job description matching "the Google job"' in result["reply"]
    assert tools.calls == []


async def test_most_recent_resume_is_used_with_a_note() -> None:
    tools = FakeTools([RESUME, OLD_RESUME], [NIMBUS])
    result = await run(tools, FakePlanner(AgentPlan(intent=Intent.MATCH_JOB)))
    assert tools.calls == [("match", RESUME.id, NIMBUS.id)]
    assert result["reply"].startswith("_I used your most recent resume, priya_resume.pdf._")


async def test_explicit_ids_win_over_references() -> None:
    tools = FakeTools([RESUME, OLD_RESUME], [NIMBUS, ACME])
    plan = AgentPlan(intent=Intent.MATCH_JOB, job_reference="Nimbus")
    await run(tools, FakePlanner(plan), explicit_resume_id=OLD_RESUME.id, explicit_job_id=ACME.id)
    assert tools.calls == [("match", OLD_RESUME.id, ACME.id)]


async def test_document_still_being_analyzed() -> None:
    tools = FakeTools([doc("resume", "new_cv.pdf", status="processing")], [NIMBUS])
    result = await run(tools, FakePlanner(AgentPlan(intent=Intent.MATCH_JOB)))
    assert result["status"] == "failed"
    assert 'its status is "being analyzed"' in result["reply"]
    assert tools.calls == []


async def test_tool_errors_become_replies() -> None:
    class FailingTools(FakeTools):
        async def match(self, user_id, resume_id, job_id):  # type: ignore[no-untyped-def]
            raise ConflictError("The resume cannot be matched yet: it is still being analyzed.")

    result = await run(FailingTools([RESUME], [NIMBUS]), FakePlanner(AgentPlan(intent=Intent.MATCH_JOB)))
    assert result["status"] == "failed"
    assert result["reply"] == "I couldn't complete that: The resume cannot be matched yet: it is still being analyzed."


# ---------- consequential actions ----------


async def test_delete_only_proposes_and_waits_for_confirmation() -> None:
    tools = FakeTools([RESUME, OLD_RESUME], [NIMBUS])
    plan = AgentPlan(intent=Intent.DELETE_RESUME, resume_reference="my 2023 resume")
    result = await run(tools, FakePlanner(plan))
    assert result["status"] == "awaiting_confirmation"
    pending: PendingAction = result["pending_action"]
    assert pending.action == "delete_resume" and pending.target_id == OLD_RESUME.id
    assert pending.expires_at > datetime.now(UTC)
    assert tools.calls == []  # nothing deleted yet
    assert nodes(result) == ["understand", "resolve", "request_confirmation"]


async def test_delete_never_defaults_to_the_latest_document() -> None:
    tools = FakeTools([RESUME, OLD_RESUME], [NIMBUS])
    result = await run(tools, FakePlanner(AgentPlan(intent=Intent.DELETE_RESUME)))
    assert result["status"] == "needs_clarification"
    assert "pending_action" not in result


def _pending(target: DocumentInfo, action: str = "delete_resume") -> PendingAction:
    return PendingAction(
        action=action,  # type: ignore[arg-type]
        target_id=target.id,
        target_name=target.name,
        description="Delete it.",
        expires_at=datetime.now(UTC) + timedelta(minutes=5),
    )


async def test_confirmed_action_is_executed_without_planning() -> None:
    tools, planner = FakeTools([RESUME], []), FakePlanner(LLMUnavailableError("must not be called"))
    result = await run(tools, planner, decision=True, pending_action=_pending(RESUME))
    assert tools.calls == [("delete_resume", RESUME.id)]
    assert planner.calls == 0
    assert result["reply"] == "Done: **priya_resume.pdf** was deleted."


async def test_cancelled_action_is_not_executed() -> None:
    tools = FakeTools([RESUME], [])
    result = await run(tools, FakePlanner(), decision=False, pending_action=_pending(RESUME))
    assert tools.calls == []
    assert "was not deleted" in result["reply"]


async def test_confirmed_action_on_a_document_that_is_already_gone() -> None:
    tools = FakeTools([], [])
    result = await run(tools, FakePlanner(), decision=True, pending_action=_pending(RESUME))
    assert result["status"] == "failed"
    assert "no longer exists" in result["reply"]


# ---------- failure handling ----------


async def test_planner_is_retried_once_on_timeout() -> None:
    planner = FakePlanner(LLMTimeoutError("slow"), AgentPlan(intent=Intent.HELP))
    result = await run(FakeTools([], []), planner)
    assert planner.calls == 2
    assert result["status"] == "completed"


async def test_planner_failure_after_retry_propagates() -> None:
    planner = FakePlanner(LLMTimeoutError("slow"))
    with pytest.raises(LLMTimeoutError):
        await run(FakeTools([], []), planner)
    assert planner.calls == 2


# ---------- resolver ----------


def test_resolver_rules() -> None:
    documents = [RESUME, OLD_RESUME]
    assert resolve("my latest resume", documents, kind_label="resume").document == RESUME
    assert resolve("my oldest CV", documents, kind_label="resume").document == OLD_RESUME
    assert resolve("the 2023 one", documents, kind_label="resume").document == OLD_RESUME
    assert resolve(None, [RESUME], kind_label="resume").document == RESUME  # only one: unambiguous
    ambiguous = resolve("my resume", documents, kind_label="resume")
    assert ambiguous.document is None and ambiguous.candidates == documents
    missing = resolve(None, documents, kind_label="resume", explicit_id=uuid.uuid4())
    assert missing.document is None and missing.problem == "The selected resume was not found."
    assert resolve(None, [], kind_label="resume").problem == "You don't have any resumes yet."


# ---------- conversation focus ("that job") ----------


def test_resolver_uses_the_conversation_for_that_job() -> None:
    jobs = [NIMBUS, ACME, ACME_ML]
    resolution = resolve("that job", jobs, kind_label="job description", recent_id=ACME.id)
    assert resolution.document == ACME
    assert resolution.note == "I assumed you mean Data Engineer at Acme Corp, from our conversation."
    # A named job still wins over the conversation.
    assert resolve("the Nimbus job", jobs, kind_label="job description", recent_id=ACME.id).document == NIMBUS
    # No reference: the conversation's job only for read-only requests...
    assert resolve(None, jobs, kind_label="job description", recent_id=ACME.id, read_only=True).document == ACME
    # ...a delete without "that"/"it" must name the job.
    assert resolve(None, jobs, kind_label="job description", recent_id=ACME.id).document is None


async def test_without_reference_or_conversation_a_job_is_never_guessed() -> None:
    tools = FakeTools([RESUME], [NIMBUS, ACME])
    result = await run(tools, FakePlanner(AgentPlan(intent=Intent.MATCH_JOB)))
    assert result["status"] == "needs_clarification"
    assert tools.calls == []


async def test_follow_up_about_that_job() -> None:
    tools = FakeTools([RESUME], [NIMBUS, ACME])
    plan = AgentPlan(intent=Intent.IMPROVE_FOR_JOB, job_reference="that job")
    result = await run(tools, FakePlanner(plan), recent_job_id=ACME.id)
    assert tools.calls == [("match", RESUME.id, ACME.id)]
    assert "from our conversation" in result["reply"]


async def test_delete_it_refers_to_the_conversation_and_still_needs_confirmation() -> None:
    tools = FakeTools([RESUME], [NIMBUS, ACME])
    plan = AgentPlan(intent=Intent.DELETE_JOB, job_reference="it")
    result = await run(tools, FakePlanner(plan), recent_job_id=NIMBUS.id)
    assert result["status"] == "awaiting_confirmation"
    assert result["pending_action"].target_id == NIMBUS.id
    assert tools.calls == []
