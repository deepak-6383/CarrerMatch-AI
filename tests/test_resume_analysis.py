"""Unit tests for the AI Resume Analyzer: rule-based checks and verification of AI suggestions."""

from datetime import date

import pytest

from app.schemas.resume import ResumeData
from app.schemas.resume_analysis import LLMResumeReview
from app.services.resume_analysis.checks import analyze_rules, bullet_issues_of, check_sections
from app.services.resume_analysis.reviewer import build_prompt, unsupported_numbers, verify_review
from tests.factories import SAMPLE_RESUME_DATA, SAMPLE_RESUME_TEXT

TODAY = date(2026, 12, 18)


def _resume(**overrides: object) -> ResumeData:
    return ResumeData.model_validate({**SAMPLE_RESUME_DATA, **overrides})


# ---------- bullet points ----------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Built a REST API serving 2M requests/day with FastAPI.", []),
        ("Responsible for maintaining the payment service and its tests.", ["weak_opening", "no_metric"]),
        ("• Worked on dashboards for the sales team using React.", ["weak_opening", "no_metric"]),
        ("Fixed bugs.", ["too_short", "no_metric"]),
        ("Reduced report generation time by 40% for 12 teams.", []),
        ("Led a team of five engineers to migrate the billing system.", []),
    ],
)
def test_bullet_issues(text: str, expected: list[str]) -> None:
    assert bullet_issues_of(text) == expected


def test_very_long_bullet_is_flagged() -> None:
    assert "too_long" in bullet_issues_of("Built " + "the service and " * 20 + "in 2024.")


# ---------- sections ----------


def test_sections_report_missing_contact_details() -> None:
    data = _resume(contact={"full_name": "Priya", "email": None, "phone": None, "location": None, "links": []})
    missing = {s.key for s in check_sections(data) if not s.present}
    assert {"email", "phone", "links"} <= missing
    email = next(s for s in check_sections(data) if s.key == "email")
    assert email.importance == "required" and email.tip


def test_projects_are_required_without_experience() -> None:
    sections = {s.key: s for s in check_sections(_resume(experience=[]))}
    assert sections["projects"].importance == "required"
    assert sections["experience"].importance == "recommended"  # projects exist, so experience is not required


# ---------- full rule analysis ----------


def test_sample_resume_analysis_is_explainable() -> None:
    findings = analyze_rules(_resume(), TODAY)
    assert 0 <= findings.overall_score <= 100
    assert {c.key for c in findings.components} == {"completeness", "descriptions", "achievements", "experience", "skills", "projects"}
    assert sum(c.weight for c in findings.components) == 100
    assert all(c.explanation for c in findings.components)
    assert findings.experience.role_count == 2
    assert findings.experience.total_years is not None


def test_weak_resume_scores_lower_and_gets_high_priority_advice() -> None:
    weak = _resume(
        summary=None,
        experience=[
            {"job_title": "Developer", "company": "Acme", "start_date": None, "end_date": None,
             "highlights": ["Responsible for the website.", "Worked on bugs."]},
        ],
    )
    strong, poor = analyze_rules(_resume(), TODAY), analyze_rules(weak, TODAY)
    assert poor.overall_score < strong.overall_score
    assert poor.recommendations[0].priority == "high"
    categories = {r.category for r in poor.recommendations}
    assert {"descriptions", "achievements", "experience", "summary"} <= categories
    assert poor.experience.roles_without_dates == ["Developer at Acme"]


def test_components_that_do_not_apply_are_not_counted() -> None:
    findings = analyze_rules(_resume(projects=[]), TODAY)  # has experience, no projects
    projects = next(c for c in findings.components if c.key == "projects")
    assert projects.score is None
    assert "not scored" in projects.explanation


def test_fresher_without_experience_is_judged_on_projects() -> None:
    findings = analyze_rules(_resume(experience=[]), TODAY)
    experience = next(c for c in findings.components if c.key == "experience")
    assert experience.score is None
    assert findings.experience.total_bullets >= 1  # project descriptions are reviewed instead


def test_empty_resume_does_not_crash() -> None:
    findings = analyze_rules(ResumeData(), TODAY)
    assert findings.rating == "needs_work"
    assert "Full name" in findings.missing_sections


# ---------- AI suggestion verification ----------

BULLET = SAMPLE_RESUME_DATA["experience"][1]["highlights"][0]  # "Developed internal dashboards ..."


def _review(**overrides: object) -> LLMResumeReview:
    base = {
        "suggested_summary": "Backend developer building REST APIs with FastAPI and PostgreSQL.",
        "strengths": ["Built a high-traffic API (2M requests/day)."],
        "bullet_rewrites": [{"original": BULLET, "improved": "Built internal React and Django dashboards used by [N] analysts.", "reason": "Action verb + result"}],
        "project_suggestions": [{"project": "Expense Tracker", "suggestion": "Explain the problem it solves and add a GitHub link."}],
    }
    return LLMResumeReview.model_validate({**base, **overrides})


def test_grounded_suggestions_are_kept() -> None:
    review, dropped = verify_review(_review(), _resume(), SAMPLE_RESUME_TEXT)
    assert dropped == 0
    assert review.bullet_rewrites[0].original == BULLET
    assert review.project_suggestions[0].project == "Expense Tracker"
    assert review.suggested_summary


def test_invented_numbers_are_dropped_but_placeholders_allowed() -> None:
    assert unsupported_numbers("Cut latency by [X%] for 2M requests", SAMPLE_RESUME_TEXT) == []
    assert unsupported_numbers("Served 37 enterprise clients", SAMPLE_RESUME_TEXT) == ["37"]

    invented = _review(
        suggested_summary="Engineer with 9 years of experience.",
        strengths=["Managed a team of 37 engineers."],
        bullet_rewrites=[{"original": BULLET, "improved": "Built dashboards used by 500 analysts.", "reason": "x"}],
    )
    review, dropped = verify_review(invented, _resume(), SAMPLE_RESUME_TEXT)
    assert review.suggested_summary is None
    assert review.strengths == []
    assert review.bullet_rewrites == []
    assert dropped == 3


def test_rewrites_of_text_not_in_the_resume_are_dropped() -> None:
    review, dropped = verify_review(
        _review(bullet_rewrites=[{"original": "Led the company's AI strategy.", "improved": "Led AI strategy.", "reason": "x"}]),
        _resume(),
        SAMPLE_RESUME_TEXT,
    )
    assert review.bullet_rewrites == [] and dropped == 1


def test_unknown_projects_and_unchanged_rewrites_are_dropped() -> None:
    review, dropped = verify_review(
        _review(
            project_suggestions=[{"project": "Rocket Launcher", "suggestion": "Add details."}],
            bullet_rewrites=[{"original": BULLET, "improved": BULLET, "reason": "same"}],
        ),
        _resume(),
        SAMPLE_RESUME_TEXT,
    )
    assert review.project_suggestions == [] and review.bullet_rewrites == []
    assert dropped == 2


def test_too_many_suggestions_are_truncated_not_rejected() -> None:
    review, _ = verify_review(_review(strengths=[f"Strength {chr(65 + i)}" for i in range(7)]), _resume(), SAMPLE_RESUME_TEXT)
    assert len(review.strengths) == 4


def test_prompt_contains_resume_and_flagged_bullets() -> None:
    findings = analyze_rules(_resume(), TODAY)
    prompt = build_prompt(_resume(), findings.bullet_issues)
    assert "FLAGGED" in prompt and BULLET in prompt
    assert "no measurable result" in prompt
