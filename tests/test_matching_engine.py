"""Unit tests for the match engine, using the parsed sample resume/job and stubbed similarities."""

from datetime import date

from app.schemas.job_description import ExperienceRequirement, JobDescriptionData
from app.schemas.resume import ResumeData
from app.services.matching.engine import compute_match
from app.services.matching.semantic import SemanticIndex
from tests.factories import SAMPLE_JOB_DATA, SAMPLE_JOB_DESCRIPTION, SAMPLE_RESUME_DATA, SAMPLE_RESUME_TEXT
from tests.test_matching_rules import StubSemantic

TODAY = date(2026, 12, 17)
RESUME = ResumeData.model_validate(SAMPLE_RESUME_DATA)
JOB = JobDescriptionData.model_validate(SAMPLE_JOB_DATA)

API_RESPONSIBILITY = JOB.responsibilities[0]
API_HIGHLIGHT = RESUME.experience[0].highlights[0]
DB_RESPONSIBILITY = JOB.responsibilities[1]
DB_HIGHLIGHT = RESUME.experience[0].highlights[1]


def _match(resume: ResumeData = RESUME, job: JobDescriptionData = JOB, semantic: SemanticIndex | None = None):  # type: ignore[no-untyped-def]
    return compute_match(
        resume, SAMPLE_RESUME_TEXT, job, SAMPLE_JOB_DESCRIPTION, semantic or SemanticIndex.unavailable(), today=TODAY
    )


def _component(result, key: str):  # type: ignore[no-untyped-def]
    return next(c for c in result.components if c.key == key)


def test_sample_match_without_embeddings() -> None:
    result = _match()

    assert [s.skill for s in result.matched_skills] == ["Python", "FastAPI", "PostgreSQL", "Docker", "communication", "AWS"]
    assert [s.skill for s in result.missing_skills] == ["Redis", "CI/CD", "Kubernetes"]
    assert _component(result, "skills").score == 68.8  # (5 + 0.5) / (7 + 1)

    # Jun 2022 - Dec 2026 is relevant (FastAPI, PostgreSQL); the React/Django role is not.
    assert result.experience.total_years == 5.3
    assert result.experience.relevant_years == 4.5
    assert result.experience.meets_requirement is True
    assert [r.is_relevant for r in result.experience.roles] == [True, False]

    assert result.education.status == "met"
    assert _component(result, "semantic").score is None
    assert not result.semantic_similarity_available
    # Semantic (20) is excluded and the rest re-weighted: (40*68.75 + 25*100 + 15*100) / 80
    assert result.overall_score == 84
    assert result.rating == "excellent"


def test_missing_mandatory_skill_recommendation_quotes_the_job() -> None:
    result = _match()
    redis = next(r for r in result.recommendations if "Redis" in r.message)
    assert redis.priority == "high"
    assert redis.evidence == "Hands-on experience with PostgreSQL and Redis."
    assert result.recommendations[0].priority == "high"
    # Without embeddings there is no basis to call responsibilities unsupported.
    assert not any(r.category == "responsibilities" for r in result.recommendations)


def test_responsibility_evidence_with_embeddings() -> None:
    semantic = StubSemantic({(API_RESPONSIBILITY, API_HIGHLIGHT): 0.82, (DB_RESPONSIBILITY, DB_HIGHLIGHT): 0.68})
    result = _match(semantic=semantic)

    by_requirement = {r.requirement: r for r in result.responsibilities}
    supported = by_requirement[API_RESPONSIBILITY]
    assert supported.status == "supported"
    assert supported.evidence == API_HIGHLIGHT
    assert supported.evidence_source == "Experience: Software Engineer at Acme Analytics Pvt Ltd"
    assert by_requirement[DB_RESPONSIBILITY].status == "partial"
    assert by_requirement["Build event-driven services with Kafka."].status == "unsupported"
    assert by_requirement["Build event-driven services with Kafka."].evidence is None

    # (1 + 0.5 + 0 + 0) / 4 responsibilities
    assert _component(result, "semantic").score == 37.5
    assert result.semantic_similarity_available
    assert any(r.category == "responsibilities" and "Kafka" in (r.evidence or "") for r in result.recommendations)


def test_unrelated_field_of_study_is_partially_met() -> None:
    job = JOB.model_copy(update={"education_requirements": ["Bachelor's degree in Mechanical Engineering"]})
    result = _match(job=job, semantic=StubSemantic(default=0.4))
    assert result.education.status == "partially_met"


def test_insufficient_degree_level() -> None:
    job = JOB.model_copy(update={"education_requirements": ["Master's degree in Computer Science"]})
    result = _match(job=job)
    assert result.education.status == "not_met"
    assert result.education.required_level == "master"
    assert result.education.candidate_level == "bachelor"


def test_experience_gap_and_unstated_years() -> None:
    senior = JOB.model_copy(update={"experience": ExperienceRequirement(min_years=8)})
    result = _match(job=senior)
    assert result.experience.meets_requirement is False
    assert _component(result, "experience").score == 56.2  # 4.5 / 8
    assert any(r.category == "experience" and r.priority == "high" for r in result.recommendations)

    no_years = JOB.model_copy(update={"experience": ExperienceRequirement()})
    result = _match(job=no_years)
    assert _component(result, "experience").score is None
    assert result.experience.meets_requirement is None


def test_resume_without_experience_or_education() -> None:
    empty = ResumeData.model_validate({"skills": {"technical": ["Python"]}})
    result = _match(resume=empty)
    assert result.experience.relevant_years is None
    assert result.experience.meets_requirement is False
    assert result.education.status == "not_met"
    assert result.overall_score < 45
    assert result.rating == "low"


def test_job_without_requirements_gives_zero_with_warning() -> None:
    result = _match(job=JobDescriptionData())
    assert result.overall_score == 0
    assert result.warnings


def test_qualification_naming_skills_is_credited_by_skill_matches() -> None:
    job = JOB.model_copy(
        update={"technical_qualifications": ["Experience with Docker and CI/CD pipelines.", "Hands-on Python and AWS."]}
    )
    result = _match(job=job, semantic=StubSemantic(default=0.4))
    docker_cicd, python_aws = result.qualifications
    assert docker_cicd.status == "partial"  # Docker matched, CI/CD missing
    assert docker_cicd.evidence == "Skills section: Docker"
    assert docker_cicd.evidence_source == "Skill match"
    assert python_aws.status == "supported"
