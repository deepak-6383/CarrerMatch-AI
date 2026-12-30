"""Combine all matching components into one explainable result.

Score = weighted average of the components that could be evaluated:
  skills        40  structured skill matching (deterministic, with synonyms)
  experience    25  years of *relevant* experience vs the job's minimum
  semantic      20  how well resume evidence supports each job responsibility (embeddings)
  requirements  15  education level + technical qualifications
A component that cannot be evaluated (e.g. the job states no minimum years) is left
out and the others are re-weighted, instead of silently scoring it as 0 or 100.
"""

from dataclasses import dataclass
from datetime import date

from app.schemas.job_description import JobDescriptionData
from app.schemas.match import (
    ComponentScore,
    EducationMatch,
    ExperienceMatch,
    MatchResultData,
    ProjectRelevance,
    Recommendation,
    RequirementEvidence,
    RoleRelevance,
    SkillMatch,
)
from app.schemas.resume import ResumeData
from app.services.matching.education import highest_candidate_level, required_level
from app.services.matching.experience import role_duration, total_experience_years
from app.services.matching.semantic import SemanticIndex
from app.services.matching.skills import match_skill, resume_skill_pool, skills_score
from app.services.text_utils import TextIndex, line_containing

WEIGHTS = {"skills": 40, "experience": 25, "semantic": 20, "requirements": 15}
EVIDENCE_CREDIT = {"supported": 1.0, "partial": 0.5, "unsupported": 0.0}
EDUCATION_CREDIT = {"met": 1.0, "partially_met": 0.75, "unknown": 0.5, "not_met": 0.25}
MAX_RECOMMENDATIONS = 10


@dataclass(frozen=True)
class Evidence:
    """One piece of resume content that can support a job requirement."""

    text: str
    source: str


def resume_evidence(resume: ResumeData) -> list[Evidence]:
    items: list[Evidence] = []
    if resume.summary:
        items.append(Evidence(resume.summary, "Summary"))
    for exp in resume.experience:
        role = " at ".join(filter(None, [exp.job_title, exp.company])) or "Experience"
        items += [Evidence(h, f"Experience: {role}") for h in exp.highlights]
    for project in resume.projects:
        text = ": ".join(filter(None, [project.name, project.description]))
        if text:
            items.append(Evidence(text, f"Project: {project.name or 'unnamed'}"))
    for cert in resume.certifications:
        if cert.name:
            items.append(Evidence(" - ".join(filter(None, [cert.name, cert.issuer])), "Certification"))
    return items


def semantic_texts(resume: ResumeData, job: JobDescriptionData) -> tuple[list[str], list[str]]:
    """All job-side (query) and resume-side (document) texts that the engine compares."""
    queries = (
        job.mandatory_skills
        + job.preferred_skills
        + job.responsibilities
        + job.technical_qualifications
        + job.education_requirements
    )
    documents = [s.name for s in resume_skill_pool(resume)] + [e.text for e in resume_evidence(resume)]
    documents += [_education_text(e) for e in resume.education]
    return queries, documents


def _education_text(item) -> str:  # type: ignore[no-untyped-def]
    return " in ".join(filter(None, [item.degree, item.field_of_study]))


def _assess_requirements(
    requirements: list[str], evidence: list[Evidence], semantic: SemanticIndex
) -> list[RequirementEvidence]:
    by_text = {e.text: e for e in evidence}
    results = []
    for requirement in requirements:
        best = semantic.best_match(requirement, list(by_text))
        if best is None:
            results.append(RequirementEvidence(requirement=requirement, status="unsupported"))
            continue
        text, similarity = best
        status = (
            "supported" if similarity >= semantic.thresholds.supported else "partial" if similarity >= semantic.thresholds.partial else "unsupported"
        )
        shown = status != "unsupported"
        results.append(
            RequirementEvidence(
                requirement=requirement,
                status=status,
                evidence=text if shown else None,
                evidence_source=by_text[text].source if shown else None,
                similarity=similarity,
            )
        )
    return results


def _credit_named_skills(items: list[RequirementEvidence], skills: list[SkillMatch]) -> list[RequirementEvidence]:
    """Qualifications like "Experience with Docker and CI/CD" are also evidenced by the skill matches:
    all named skills matched -> supported, some -> partial (never lowers a semantic result)."""
    rank = {"unsupported": 0, "partial": 1, "supported": 2}
    updated = []
    for item in items:
        index = TextIndex(item.requirement)
        named = [s for s in skills if index.contains_term(s.skill)]
        matched = [s for s in named if s.status == "matched"]
        status = "supported" if named and len(matched) == len(named) else "partial" if matched else "unsupported"
        if rank[status] > rank[item.status]:
            evidence = "; ".join(s.resume_evidence or s.skill for s in matched)
            item = item.model_copy(update={"status": status, "evidence": evidence, "evidence_source": "Skill match"})
        updated.append(item)
    return updated


def _evidence_score(items: list[RequirementEvidence], semantic: SemanticIndex) -> float | None:
    if not items or not semantic.available:
        return None
    return sum(EVIDENCE_CREDIT[i.status] for i in items) / len(items)


def _assess_experience(
    resume: ResumeData, job: JobDescriptionData, semantic: SemanticIndex, today: date
) -> tuple[ExperienceMatch, float | None, str]:
    job_skills = job.mandatory_skills + job.preferred_skills
    durations = [role_duration(item, today) for item in resume.experience]
    roles: list[RoleRelevance] = []
    relevant = []
    for duration in durations:
        item = duration.item
        role_index = TextIndex("\n".join(filter(None, [item.job_title, *item.highlights])))
        mentioned = [s for s in job_skills if role_index.contains_term(s)]
        support = max(
            (s for h in item.highlights for r in job.responsibilities if (s := semantic.similarity(r, h)) is not None),
            default=None,
        )
        if mentioned:
            reason = "Uses required skills: " + ", ".join(mentioned[:5])
        elif support is not None and support >= semantic.thresholds.partial:
            reason = "Work described is similar to the job's responsibilities"
        else:
            reason = "No overlap with the job's skills or responsibilities"
        is_relevant = bool(mentioned) or (support is not None and support >= semantic.thresholds.partial)
        if is_relevant:
            relevant.append(duration)
        roles.append(
            RoleRelevance(
                job_title=item.job_title,
                company=item.company,
                years=round(duration.months / 12, 1) if duration.months is not None else None,
                is_relevant=is_relevant,
                reason=reason,
            )
        )

    total_years = total_experience_years(durations)
    relevant_years = total_experience_years(relevant) if relevant else (0.0 if durations else None)
    min_years = job.experience.min_years

    if min_years is None:
        score, explanation = None, "The job does not state a minimum number of years of experience."
    elif not resume.experience:
        score, explanation = 0.0, f"The job asks for {min_years:g}+ years; the resume lists no professional experience."
    elif relevant_years is None or total_years is None:
        score, explanation = None, "The resume's experience dates could not be read, so years could not be compared."
    elif min_years == 0:
        score, explanation = 1.0, "The job has no minimum experience requirement."
    else:
        score = min(1.0, relevant_years / min_years)
        explanation = (
            f"{relevant_years:g} years of relevant experience (of {total_years:g} in total) "
            f"against a minimum of {min_years:g} years."
        )

    match = ExperienceMatch(
        required_min_years=min_years,
        required_max_years=job.experience.max_years,
        total_years=total_years,
        relevant_years=relevant_years,
        meets_requirement=None if score is None else score >= 1.0,
        roles=roles,
    )
    return match, score, explanation


def _assess_education(resume: ResumeData, job: JobDescriptionData, semantic: SemanticIndex) -> tuple[EducationMatch, float | None]:
    requirements = job.education_requirements
    needed = required_level(requirements)
    level, item = highest_candidate_level(resume.education)
    degree_text = _education_text(item) if item else (_education_text(resume.education[0]) if resume.education else None)

    def result(status: str, explanation: str) -> EducationMatch:
        return EducationMatch(
            status=status,  # type: ignore[arg-type]
            requirements=requirements,
            required_level=needed.name.lower() if needed else None,
            candidate_level=level.name.lower() if level else None,
            candidate_degree=degree_text,
            explanation=explanation,
        )

    if not requirements:
        return result("not_required", "The job states no education requirement."), None
    if not resume.education:
        return result("not_met", "The job has an education requirement, but the resume lists no education."), 0.0
    if needed is None:
        return result("unknown", "The required degree level could not be determined from the job description."), None
    if level is None:
        match = result("unknown", f"The resume's degree ('{degree_text}') could not be classified.")
        return match, EDUCATION_CREDIT["unknown"]
    if level < needed:
        match = result("not_met", f"The job asks for a {needed.name.lower()} degree; the resume shows {level.name.lower()} level.")
        return match, EDUCATION_CREDIT["not_met"]

    # Level is sufficient; check the field of study when embeddings are available.
    field_similarity = max(
        (s for r in requirements if degree_text and (s := semantic.similarity(r, degree_text)) is not None), default=None
    )
    lenient = any("related" in r.lower() or "equivalent" in r.lower() for r in requirements)
    if field_similarity is not None and field_similarity < semantic.thresholds.partial and not lenient:
        match = result("partially_met", f"Degree level is sufficient, but '{degree_text}' may not be the requested field.")
        return match, EDUCATION_CREDIT["partially_met"]
    return result("met", f"'{degree_text}' satisfies the {needed.name.lower()} degree requirement."), EDUCATION_CREDIT["met"]


def _relevant_projects(resume: ResumeData, job: JobDescriptionData, semantic: SemanticIndex) -> list[ProjectRelevance]:
    job_skills = job.mandatory_skills + job.preferred_skills
    projects = []
    for project in resume.projects:
        text = ": ".join(filter(None, [project.name, project.description]))
        index = TextIndex("\n".join([text, *project.technologies]))
        matched = [s for s in job_skills if index.contains_term(s)]
        similarity = max(
            (s for r in job.responsibilities if text and (s := semantic.similarity(r, text)) is not None), default=None
        )
        if matched or (similarity is not None and similarity >= semantic.thresholds.partial):
            projects.append(ProjectRelevance(name=project.name, matched_skills=matched, similarity=similarity))
    return sorted(projects, key=lambda p: (len(p.matched_skills), p.similarity or 0), reverse=True)


def _recommendations(
    skills: list[SkillMatch],
    experience: ExperienceMatch,
    responsibilities: list[RequirementEvidence],
    qualifications: list[RequirementEvidence],
    education: EducationMatch,
    job_text: str,
    semantic_available: bool,
) -> list[Recommendation]:
    job_index = TextIndex(job_text)

    def job_line(term: str) -> str | None:
        span = job_index.find(term)
        return line_containing(job_text, span) if span else None

    recs: list[Recommendation] = []
    for s in skills:
        if s.status == "missing" and s.importance == "mandatory":
            recs.append(Recommendation(priority="high", category="skills", evidence=job_line(s.skill), message=(
                f"The job requires {s.skill}, which does not appear in your resume. If you have used it, "
                f"add it to your skills and show where you applied it."
            )))  # fmt: skip
        elif s.status == "partial" and s.importance == "mandatory":
            recs.append(Recommendation(priority="medium", category="skills", evidence=job_line(s.skill), message=(
                f"Your resume mentions {s.related_resume_skill}, which is related to the required {s.skill}. "
                f"Name {s.skill} explicitly if you have experience with it."
            )))  # fmt: skip
    if experience.meets_requirement is False:
        recs.append(Recommendation(priority="high", category="experience", evidence=job_line("experience"), message=(
            f"The job asks for {experience.required_min_years:g}+ years of experience; your resume shows about "
            f"{experience.relevant_years or 0:g} years of relevant experience. Highlight the relevant work you have done, "
            f"including projects and internships."
        )))  # fmt: skip
    # Without embeddings every requirement looks "unsupported", so don't advise on them.
    if not semantic_available:
        responsibilities, qualifications = [], []
    for r in [r for r in responsibilities if r.status == "unsupported"][:3]:
        recs.append(Recommendation(priority="medium", category="responsibilities", evidence=r.requirement, message=(
            "No line in your resume clearly shows experience with this responsibility. If you have done similar "
            "work, add a bullet point describing it, ideally with a measurable result."
        )))  # fmt: skip
    if education.status in ("not_met", "partially_met"):
        recs.append(Recommendation(priority="medium", category="education", evidence="; ".join(education.requirements),
                                   message=education.explanation))  # fmt: skip
    for q in [q for q in qualifications if q.status == "unsupported"][:2]:
        recs.append(Recommendation(priority="low", category="qualifications", evidence=q.requirement, message=(
            "This qualification is not reflected in your resume. Mention it if it applies to you."
        )))  # fmt: skip
    for s in [s for s in skills if s.status == "missing" and s.importance == "preferred"][:3]:
        recs.append(Recommendation(priority="low", category="skills", evidence=job_line(s.skill), message=(
            f"{s.skill} is a nice-to-have for this job and is not in your resume."
        )))  # fmt: skip

    order = {"high": 0, "medium": 1, "low": 2}
    return sorted(recs, key=lambda r: order[r.priority])[:MAX_RECOMMENDATIONS]


def _rating(score: int) -> str:
    return "excellent" if score >= 80 else "good" if score >= 65 else "fair" if score >= 45 else "low"


def compute_match(
    resume: ResumeData,
    resume_text: str,
    job: JobDescriptionData,
    job_text: str,
    semantic: SemanticIndex,
    *,
    today: date,
    warnings: list[str] | None = None,
) -> MatchResultData:
    warnings = list(warnings or [])
    resume_index = TextIndex(resume_text)
    pool = resume_skill_pool(resume)

    skills = [match_skill(s, "mandatory", pool, resume_text, resume_index, semantic) for s in job.mandatory_skills]
    skills += [match_skill(s, "preferred", pool, resume_text, resume_index, semantic) for s in job.preferred_skills]
    skill_score = skills_score(skills)

    experience, experience_score, experience_explanation = _assess_experience(resume, job, semantic, today)

    evidence = resume_evidence(resume)
    responsibilities = _assess_requirements(job.responsibilities, evidence, semantic)
    qualifications = _credit_named_skills(_assess_requirements(job.technical_qualifications, evidence, semantic), skills)
    semantic_score = _evidence_score(responsibilities, semantic)

    education, education_score = _assess_education(resume, job, semantic)
    requirement_parts = [s for s in (education_score, _evidence_score(qualifications, semantic)) if s is not None]
    requirements_score = sum(requirement_parts) / len(requirement_parts) if requirement_parts else None

    mandatory = [s for s in skills if s.importance == "mandatory"]
    matched_mandatory = sum(s.status == "matched" for s in mandatory)
    supported = sum(r.status == "supported" for r in responsibilities)

    components = [
        ComponentScore(
            key="skills", label="Skill match", weight=WEIGHTS["skills"], score=_pct(skill_score),
            explanation=(
                f"{sum(s.status == 'matched' for s in skills)} matched, {sum(s.status == 'partial' for s in skills)} "
                f"partially matched and {sum(s.status == 'missing' for s in skills)} missing of {len(skills)} job skills "
                f"({matched_mandatory}/{len(mandatory)} mandatory). Mandatory skills count double."
                if skills else "The job description lists no skills."
            ),
        ),
        ComponentScore(key="experience", label="Relevant experience", weight=WEIGHTS["experience"],
                       score=_pct(experience_score), explanation=experience_explanation),
        ComponentScore(
            key="semantic", label="Responsibility fit (semantic similarity)", weight=WEIGHTS["semantic"],
            score=_pct(semantic_score),
            explanation=(
                f"{supported} of {len(responsibilities)} responsibilities are clearly supported by resume content."
                if semantic_score is not None
                else "Not evaluated: " + ("no responsibilities listed." if not responsibilities else "embeddings unavailable.")
            ),
        ),
        ComponentScore(
            key="requirements", label="Requirement alignment", weight=WEIGHTS["requirements"],
            score=_pct(requirements_score),
            explanation=education.explanation + (
                f" {sum(q.status != 'unsupported' for q in qualifications)} of {len(qualifications)} technical "
                f"qualifications are reflected in the resume." if qualifications and semantic.available else ""
            ),
        ),
    ]  # fmt: skip

    available = [c for c in components if c.score is not None]
    weight_sum = sum(c.weight for c in available)
    overall = round(sum(c.weight * c.score for c in available) / weight_sum) if weight_sum else 0  # type: ignore[operator]
    if not available:
        warnings.append("Not enough information to compute a score: the job description has no analyzable requirements.")
    rating = _rating(overall)

    summary = f"{rating.capitalize()} match ({overall}/100). "
    if mandatory:
        summary += f"You have {matched_mandatory} of {len(mandatory)} mandatory skills. "
    if experience.meets_requirement is not None:
        summary += (
            "Your relevant experience meets the requirement. "
            if experience.meets_requirement
            else "Your relevant experience is below the requirement. "
        )
    if semantic_score is not None:
        summary += f"{supported} of {len(responsibilities)} responsibilities are supported by your resume."

    return MatchResultData(
        overall_score=overall,
        rating=rating,  # type: ignore[arg-type]
        summary=summary.strip(),
        components=components,
        matched_skills=[s for s in skills if s.status == "matched"],
        partial_skills=[s for s in skills if s.status == "partial"],
        missing_skills=[s for s in skills if s.status == "missing"],
        experience=experience,
        responsibilities=responsibilities,
        qualifications=qualifications,
        education=education,
        relevant_projects=_relevant_projects(resume, job, semantic),
        recommendations=_recommendations(skills, experience, responsibilities, qualifications, education, job_text, semantic.available),
        semantic_similarity_available=semantic.available,
        warnings=warnings,
    )


def _pct(value: float | None) -> float | None:
    return round(value * 100, 1) if value is not None else None
