"""Turn tool results into the agent's reply (Markdown).

Replies are built from the structured results, not written by the LLM, so every score,
skill and recommendation shown is exactly what the matching engine computed.
"""

from app.schemas.assistant import AssistantAnswer
from app.schemas.dashboard import DashboardData
from app.services.agent.tools import DocumentInfo, MatchOutcome, job_name

MAX_RECOMMENDATIONS_SHOWN = 5

HELP_TEXT = """I'm your CareerMatch career agent. I can:
- **List your documents**: "What have I uploaded?"
- **Answer questions from your documents**: "What experience do I have with Python?"
- **Score your resume against a job**: "How well do I match the Nimbus job?"
- **Find your best-fitting job**: "Which of my saved jobs suits me best?"
- **Tell you what to improve**: "What should I improve for the Nimbus job?"
- **Do both at once**: "Which job should I apply to and what should I work on?"
- **Summarize your progress**: "How is my job search going?"
- **Delete a resume or job description** (I'll ask you to confirm first)."""

UNSUPPORTED_TEXT = (
    "Sorry, I can only help with your resumes, saved job descriptions, job matching and your job search progress.\n\n" + HELP_TEXT
)

STATUS_LABELS = {
    "parsed": "ready",
    "pending": "waiting for analysis",
    "processing": "being analyzed",
    "failed": "analysis failed",
}


def documents(resumes: list[DocumentInfo], jobs: list[DocumentInfo]) -> str:
    if not resumes and not jobs:
        return "You haven't uploaded anything yet. Upload a resume and add a job description to get started."

    def section(title: str, items: list[DocumentInfo]) -> list[str]:
        if not items:
            return [f"**{title}:** none yet."]
        return [f"**{title} ({len(items)}):**"] + [
            f"- {d.name} ({STATUS_LABELS.get(d.status, d.status)}, added {d.created_at:%d %b %Y})" for d in items
        ]

    return "\n".join(section("Resumes", resumes) + [""] + section("Job descriptions", jobs))


def _skills(items: list[str]) -> str:
    return ", ".join(items) if items else "none"


def match(outcome: MatchOutcome) -> str:
    return "\n".join(
        [
            f"**{outcome.resume_name}** vs **{outcome.job_name}**: "
            f"**{outcome.overall_score}/100** ({outcome.rating})",
            "",
            outcome.summary,
            "",
            f"- Matched skills: {_skills(outcome.matched_skills)}",
            f"- Missing required skills: {_skills(outcome.missing_mandatory_skills)}",
            f"- Missing nice-to-have skills: {_skills(outcome.missing_preferred_skills)}",
        ]
    )


def improvement_plan(outcome: MatchOutcome) -> str:
    if not outcome.recommendations:
        return f"Your resume already covers the requirements of **{outcome.job_name}** well; I have no recommendations."
    lines = [f"**What to improve for {outcome.job_name}** (most important first):"]
    for i, rec in enumerate(outcome.recommendations[:MAX_RECOMMENDATIONS_SHOWN], start=1):
        lines.append(f"{i}. **[{rec.priority}]** {rec.message}")
        if rec.evidence:
            lines.append(f'   - From the job description: "{rec.evidence}"')
    remaining = len(outcome.recommendations) - MAX_RECOMMENDATIONS_SHOWN
    if remaining > 0:
        lines.append(f"\n{remaining} more recommendation(s) are in the full match result.")
    return "\n".join(lines)


def ranking(outcomes: list[MatchOutcome], skipped: list[DocumentInfo]) -> str:
    lines = [f"**Your jobs ranked for {outcomes[0].resume_name}:**", "", "| # | Job | Score | Rating |", "|---|---|---|---|"]
    lines += [f"| {i} | {o.job_name} | {o.overall_score}/100 | {o.rating} |" for i, o in enumerate(outcomes, start=1)]
    best = outcomes[0]
    lines += ["", f"Best fit: **{best.job_name}** ({best.overall_score}/100)."]
    if best.missing_mandatory_skills:
        lines.append(f"Required skills you're missing for it: {_skills(best.missing_mandatory_skills)}.")
    if skipped:
        lines.append("\nNot included (not analyzed yet): " + ", ".join(d.name for d in skipped) + ".")
    return "\n".join(lines)


def answer(result: AssistantAnswer) -> str:
    text = result.answer
    if result.sources:
        text += "\n\n**Sources:**\n" + "\n".join(
            f"[{s.ref}] {s.document_name} - {s.section or 'header'}" for s in result.sources
        )
    return text


def clarification(problem: str, candidates: list[DocumentInfo]) -> str:
    if not candidates:
        return problem
    options = "\n".join(f"- {d.name}" for d in candidates[:10])
    return f"{problem}\n\nPlease tell me which one, for example by name:\n{options}"


def progress(data: DashboardData) -> str:
    """Job search overview from the dashboard statistics (every number is computed, none written by the AI)."""
    apps, matches, interviews, gaps = data.applications, data.matches, data.interviews, data.skill_gaps
    latest = data.resumes.latest
    if latest is None and data.jobs.total == 0 and apps.total == 0:
        return "You haven't started yet. Upload a resume and add a job description to get started."

    lines = ["**Your job search so far:**"]
    if latest is not None:
        quality = f", quality score **{latest.quality_score}/100**" if latest.quality_score is not None else ", not quality-checked yet"
        lines.append(f"- Latest resume: {latest.filename}{quality}")
    lines.append(f"- Job descriptions analyzed: **{data.jobs.analyzed}** of {data.jobs.total}")
    if matches.total and matches.best is not None:
        best = job_name(matches.best.job_title, matches.best.company_name, matches.best.updated_at)
        lines.append(
            f"- Matches: **{matches.total}**, average score **{matches.average_score}/100**; "
            f"best **{matches.best.overall_score}/100** ({best})"
        )
    else:
        lines.append("- Matches: none yet")
    lines.append(
        f"- Applications: **{apps.total}** tracked: {apps.saved} saved, {apps.applied} applied, "
        f"{apps.interview_opportunities} reached interviews, {apps.accepted} accepted, {apps.rejected} rejected "
        f"({apps.active} still active)"
    )
    if interviews.total:
        score = f", average answer score **{interviews.average_score}/100**" if interviews.average_score is not None else ""
        lines.append(f"- Interview practice: {interviews.total} interview(s), {interviews.answered_questions} answer(s) evaluated{score}")
    if gaps.gaps:
        top = ", ".join(f"{g.skill} ({g.job_count} job{'s' if g.job_count != 1 else ''})" for g in gaps.gaps[:5])
        lines.append(f"\n**Most common skill gaps** for {gaps.resume_filename}: {top}")
    return "\n".join(lines)
