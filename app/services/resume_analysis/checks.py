"""Rule-based resume quality checks (SOW Module 2).

Pure functions over the structured resume: no LLM, no database. They produce the score and
the findings, so the same resume always gets the same, explainable result.
"""

import re
from dataclasses import dataclass
from datetime import date

from app.schemas.resume import ExperienceItem, ResumeData
from app.schemas.resume_analysis import (
    AnalysisComponent,
    AnalysisRecommendation,
    BulletIssue,
    BulletIssueType,
    ExperienceOverview,
    ProjectReview,
    Rating,
    SectionCheck,
)
from app.services.matching.experience import role_duration, total_experience_years

# Openings that describe duties instead of results ("Responsible for the API" vs "Built the API").
WEAK_OPENINGS = (
    "responsible for",
    "worked on",
    "working on",
    "helped",
    "assisted",
    "involved in",
    "duties included",
    "tasked with",
    "participated in",
    "handled",
    "was part of",
    "part of",
    "did",
)
_METRIC = re.compile(
    r"\d|%|\$|₹|€|£|\b(one|two|three|four|five|six|seven|eight|nine|ten|dozens?|hundreds?|thousands?|millions?|double[d]?|triple[d]?|half)\b",
    re.IGNORECASE,
)
MIN_BULLET_WORDS = 5
MAX_BULLET_WORDS = 45
GOOD_TECHNICAL_SKILLS = 8
MIN_BULLETS_PER_ROLE = 2

ISSUE_LABELS: dict[BulletIssueType, str] = {
    "weak_opening": "starts with a duty instead of an action verb",
    "too_short": "too short to show impact",
    "too_long": "too long to scan quickly",
    "no_metric": "no measurable result",
}

# (key, label, weight). Weights add up to 100.
COMPONENTS = (
    ("completeness", "Completeness", 25),
    ("descriptions", "Description quality", 25),
    ("achievements", "Measurable achievements", 20),
    ("experience", "Experience structure", 10),
    ("skills", "Skills", 10),
    ("projects", "Projects", 10),
)
_IMPORTANCE_WEIGHT = {"required": 3, "recommended": 2, "optional": 1}


@dataclass(frozen=True)
class RuleFindings:
    sections: list[SectionCheck]
    missing_sections: list[str]
    experience: ExperienceOverview
    bullet_issues: list[BulletIssue]
    projects: list[ProjectReview]
    components: list[AnalysisComponent]
    overall_score: int
    rating: Rating
    summary: str
    recommendations: list[AnalysisRecommendation]


def role_label(item: ExperienceItem) -> str:
    return " at ".join(filter(None, [item.job_title, item.company])) or "Unnamed role"


def check_sections(data: ResumeData) -> list[SectionCheck]:
    contact = data.contact
    has_profile_link = any(word in link.lower() for link in contact.links for word in ("linkedin", "github"))
    # Without work experience, projects are what show practical skills, so they become required.
    projects_importance = "recommended" if data.experience else "required"
    checks = [
        ("name", "Full name", "required", bool(contact.full_name), None),
        ("email", "Email", "required", bool(contact.email), "Add an email address so recruiters can contact you."),
        ("phone", "Phone number", "recommended", bool(contact.phone), "Add a phone number."),
        ("location", "Location", "optional", bool(contact.location), "Add your city (and whether you can relocate or work remotely)."),
        ("links", "LinkedIn / GitHub", "recommended", has_profile_link, "Add your LinkedIn and, for technical roles, your GitHub profile."),
        ("summary", "Professional summary", "recommended", bool(data.summary), "Add a 2-3 sentence summary at the top (see the suggested summary)."),
        ("technical_skills", "Technical skills", "required", bool(data.skills.technical), "List the technologies you have used."),
        ("soft_skills", "Soft skills", "optional", bool(data.skills.soft), "Mention a few soft skills (e.g. communication, teamwork), ideally shown in your experience."),
        ("experience", "Work experience", "required" if not data.projects else "recommended", bool(data.experience), "Add internships, jobs or freelance work."),
        ("education", "Education", "required", bool(data.education), "Add your highest degree and institution."),
        ("projects", "Projects", projects_importance, bool(data.projects), "Add 2-3 projects with the technologies used and what they achieved."),
        ("certifications", "Certifications", "optional", bool(data.certifications), None),
    ]
    return [
        SectionCheck(key=key, label=label, importance=importance, present=present, tip=None if present else tip)
        for key, label, importance, present, tip in checks
    ]


def bullet_issues_of(text: str) -> list[BulletIssueType]:
    issues: list[BulletIssueType] = []
    normalized = text.strip().lower().lstrip("-•*· ")
    if normalized.startswith(WEAK_OPENINGS):
        issues.append("weak_opening")
    words = len(normalized.split())
    if words < MIN_BULLET_WORDS:
        issues.append("too_short")
    elif words > MAX_BULLET_WORDS:
        issues.append("too_long")
    if not _METRIC.search(text):
        issues.append("no_metric")
    return issues


def review_projects(data: ResumeData) -> list[ProjectReview]:
    reviews = []
    for index, project in enumerate(data.projects, start=1):
        issues = []
        description = project.description or ""
        if len(description.split()) < 8:
            issues.append("Describe what the project does and your role in it.")
        if not project.technologies:
            issues.append("List the technologies used.")
        if description and not _METRIC.search(description):
            issues.append("Add a result or scale (users, data size, speed, accuracy).")
        if not project.url:
            issues.append("Add a link (GitHub or live demo) if it is public.")
        reviews.append(ProjectReview(name=project.name or f"Project {index}", issues=issues))
    return reviews


def _rating(score: int) -> Rating:
    if score >= 80:
        return "excellent"
    if score >= 65:
        return "good"
    if score >= 45:
        return "fair"
    return "needs_work"


def analyze_rules(data: ResumeData, today: date) -> RuleFindings:
    sections = check_sections(data)
    missing = [s.label for s in sections if not s.present and s.importance != "optional"]

    # --- experience and bullet points ---
    durations = [role_duration(item, today) for item in data.experience]
    roles_without_dates = [role_label(d.item) for d in durations if d.months is None]
    roles_with_few = [role_label(item) for item in data.experience if len(item.highlights) < MIN_BULLETS_PER_ROLE]
    bullets = [(role_label(item), text) for item in data.experience for text in item.highlights if text.strip()]
    # Project descriptions also count for freshers without experience.
    if not data.experience:
        bullets += [(p.name or "Project", p.description) for p in data.projects if p.description]
    issues = [BulletIssue(role=role, text=text, issues=found) for role, text in bullets if (found := bullet_issues_of(text))]
    quantified = sum(1 for _, text in bullets if _METRIC.search(text))
    experience = ExperienceOverview(
        role_count=len(data.experience),
        total_years=total_experience_years(durations),
        roles_without_dates=roles_without_dates,
        roles_with_few_bullets=roles_with_few,
        total_bullets=len(bullets),
        quantified_bullets=quantified,
    )
    projects = review_projects(data)

    # --- component scores (0-100) ---
    weight_total = sum(_IMPORTANCE_WEIGHT[s.importance] for s in sections)
    completeness = 100 * sum(_IMPORTANCE_WEIGHT[s.importance] for s in sections if s.present) / weight_total
    structural = {"weak_opening", "too_short", "too_long"}
    weak = sum(1 for issue in issues if structural & set(issue.issues))
    descriptions = 100 * (len(bullets) - weak) / len(bullets) if bullets else 0.0
    # Having numbers in about half of the bullet points is already a strong resume.
    achievements = min(100.0, 200 * quantified / len(bullets)) if bullets else 0.0
    if data.experience:
        dated = 1 - len(roles_without_dates) / len(data.experience)
        detailed = 1 - len(roles_with_few) / len(data.experience)
        experience_score: float | None = 100 * (dated + detailed) / 2
    else:
        experience_score = None  # fresher: projects carry the weight instead
    skills = min(100.0, 100 * len(data.skills.technical) / GOOD_TECHNICAL_SKILLS) * 0.85 + (15 if data.skills.soft else 0)
    if projects:
        project_score: float | None = 100 * sum(1 for p in projects if len(p.issues) <= 1) / len(projects)
    else:
        project_score = None if data.experience else 0.0

    scores = {
        "completeness": completeness,
        "descriptions": descriptions,
        "achievements": achievements,
        "experience": experience_score,
        "skills": skills,
        "projects": project_score,
    }
    explanations = {
        "completeness": f"{len(sections) - sum(not s.present for s in sections)} of {len(sections)} sections present"
        + (f"; missing: {', '.join(missing)}" if missing else ""),
        "descriptions": f"{len(bullets) - weak} of {len(bullets)} bullet points are clear and well-sized" if bullets else "No bullet points found",
        "achievements": f"{quantified} of {len(bullets)} bullet points include a number or measurable result" if bullets else "No bullet points found",
        "experience": (
            f"{len(data.experience)} role(s); {len(roles_without_dates)} without dates, {len(roles_with_few)} with fewer than {MIN_BULLETS_PER_ROLE} bullet points"
            if data.experience
            else "No work experience: not scored (projects count instead)"
        ),
        "skills": f"{len(data.skills.technical)} technical and {len(data.skills.soft)} soft skills listed",
        "projects": (
            f"{sum(1 for p in projects if len(p.issues) <= 1)} of {len(projects)} projects are well described"
            if projects
            else ("No projects: not scored (experience counts instead)" if data.experience else "No projects listed")
        ),
    }
    components = [
        AnalysisComponent(key=key, label=label, weight=weight, score=None if scores[key] is None else round(scores[key], 1), explanation=explanations[key])  # type: ignore[arg-type]
        for key, label, weight in COMPONENTS
    ]
    # Components that do not apply are left out and the others are scaled up to 100.
    applicable = [c for c in components if c.score is not None]
    total_weight = sum(c.weight for c in applicable)
    overall = round(sum(c.weight * (c.score or 0) for c in applicable) / total_weight) if total_weight else 0
    rating = _rating(overall)

    recommendations = build_recommendations(sections, issues, experience, projects, data)
    summary = (
        f"Overall {overall}/100 ({rating.replace('_', ' ')}). "
        + (f"Missing: {', '.join(missing)}. " if missing else "All important sections are present. ")
        + (f"{quantified} of {len(bullets)} bullet points show measurable results." if bullets else "Add bullet points describing your work.")
    )
    return RuleFindings(
        sections=sections,
        missing_sections=missing,
        experience=experience,
        bullet_issues=issues,
        projects=projects,
        components=components,
        overall_score=overall,
        rating=rating,
        summary=summary,
        recommendations=recommendations,
    )


def build_recommendations(
    sections: list[SectionCheck],
    issues: list[BulletIssue],
    experience: ExperienceOverview,
    projects: list[ProjectReview],
    data: ResumeData,
) -> list[AnalysisRecommendation]:
    recs: list[AnalysisRecommendation] = []
    for section in sections:
        if section.present or not section.tip or section.key == "summary":
            continue
        priority = {"required": "high", "recommended": "medium", "optional": "low"}[section.importance]
        recs.append(AnalysisRecommendation(priority=priority, category="sections", message=section.tip))  # type: ignore[arg-type]
    if not data.summary:
        recs.append(AnalysisRecommendation(priority="medium", category="summary", message="Add a professional summary; a suggested one is shown below."))

    weak_openings = [i for i in issues if "weak_opening" in i.issues]
    if weak_openings:
        recs.append(
            AnalysisRecommendation(
                priority="high" if len(weak_openings) >= 3 else "medium",
                category="descriptions",
                message=f"{len(weak_openings)} bullet point(s) start with phrases like \"Responsible for\". Start with an action verb (Built, Led, Reduced, Automated) and the result.",
            )
        )
    sized = [i for i in issues if {"too_short", "too_long"} & set(i.issues)]
    if sized:
        recs.append(AnalysisRecommendation(priority="low", category="descriptions", message=f"{len(sized)} bullet point(s) are too short or too long; aim for one line of 10-30 words."))
    if experience.total_bullets and experience.quantified_bullets / experience.total_bullets < 0.5:
        missing_metric = experience.total_bullets - experience.quantified_bullets
        recs.append(
            AnalysisRecommendation(
                priority="high",
                category="achievements",
                message=f"{missing_metric} bullet point(s) have no measurable result. Add numbers you can back up: users, requests per second, % faster, time saved, team size.",
            )
        )
    if experience.roles_without_dates:
        recs.append(AnalysisRecommendation(priority="medium", category="experience", message="Add start and end dates (month and year) to: " + ", ".join(experience.roles_without_dates) + "."))
    if experience.roles_with_few_bullets:
        recs.append(AnalysisRecommendation(priority="medium", category="experience", message=f"Add at least {MIN_BULLETS_PER_ROLE} bullet points to: " + ", ".join(experience.roles_with_few_bullets) + "."))
    if 0 < len(data.skills.technical) < GOOD_TECHNICAL_SKILLS:
        recs.append(AnalysisRecommendation(priority="low", category="skills", message="List more of the technologies you have actually used (frameworks, databases, tools, cloud)."))
    weak_projects = [p.name for p in projects if len(p.issues) >= 2]
    if weak_projects:
        recs.append(AnalysisRecommendation(priority="medium", category="projects", message="Improve the descriptions of: " + ", ".join(weak_projects) + " (see the project review)."))
    order = {"high": 0, "medium": 1, "low": 2}
    return sorted(recs, key=lambda r: order[r.priority])
