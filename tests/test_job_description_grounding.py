import pytest

from app.schemas.job_description import ExperienceRequirement, JobDescriptionData
from app.services.job_description.grounding import ground_job_description
from tests.factories import SAMPLE_JOB_DESCRIPTION


def _ground(text: str = SAMPLE_JOB_DESCRIPTION, **fields: object) -> JobDescriptionData:
    return ground_job_description(JobDescriptionData(**fields), text)


def test_hallucinated_skills_are_removed() -> None:
    data = _ground(mandatory_skills=["Python", "Java", "Redis"], preferred_skills=["AWS", "GCP"])
    assert data.mandatory_skills == ["Python", "Redis"]
    assert data.preferred_skills == ["AWS"]


def test_skill_in_both_lists_stays_mandatory_only() -> None:
    data = _ground(mandatory_skills=["Python", "Docker"], preferred_skills=["docker", "Kubernetes"])
    assert data.mandatory_skills == ["Python", "Docker"]
    assert data.preferred_skills == ["Kubernetes"]


def test_title_and_company_must_appear_in_text() -> None:
    assert _ground(job_title="Senior Backend Engineer", company_name="Nimbus Fintech").company_name == "Nimbus Fintech"
    data = _ground(job_title="Staff Data Scientist", company_name="Google")
    assert data.job_title is None
    assert data.company_name is None


def test_glitched_spelling_is_repaired_from_the_text() -> None:
    # Seen in a real Qwen3 run: a stray ':' inside the company name.
    data = _ground(company_name="Nimbus Fint:ech", job_title="senior backend engineer (python)")
    assert data.company_name == "Nimbus Fintech"
    assert data.job_title == "Senior Backend Engineer (Python)"  # source spelling, not the model's


def test_skills_use_the_source_spelling() -> None:
    data = _ground(mandatory_skills=["postgresql", "Fast:API", "fastapi"])
    assert data.mandatory_skills == ["PostgreSQL", "FastAPI"]


def test_sentences_are_moved_out_of_skill_lists() -> None:
    # Seen in a real Qwen3 run: a full requirement sentence returned as a "preferred skill".
    sentence = "Experience designing distributed systems in a regulated (fintech) environment"
    data = _ground(mandatory_skills=["Python", "CI/CD pipelines"], preferred_skills=["AWS", sentence])
    assert data.mandatory_skills == ["Python", "CI/CD pipelines"]
    assert data.preferred_skills == ["AWS"]
    assert data.technical_qualifications == [sentence]


def test_correct_experience_years_are_kept() -> None:
    data = _ground(experience=ExperienceRequirement(min_years=4, max_years=6))
    assert (data.experience.min_years, data.experience.max_years) == (4, 6)


def test_wrong_years_are_replaced_from_the_text() -> None:
    data = _ground(experience=ExperienceRequirement(min_years=8))  # "8" is not in the text
    assert (data.experience.min_years, data.experience.max_years) == (4, 6)


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("Minimum 3+ years of experience with Python.", (3, None)),
        ("2 to 4 yrs of industry experience required.", (2, 4)),
        ("Experience: 1.5 years in data engineering.", (1.5, None)),
        ("We have 10 years of history. No experience requirement.", (None, None)),
    ],
)
def test_missing_years_are_recovered_from_experience_lines(line: str, expected: tuple) -> None:
    text = SAMPLE_JOB_DESCRIPTION.replace("4-6 years of professional experience", "professional experience")
    data = _ground(text=f"{text}\n{line}")
    assert (data.experience.min_years, data.experience.max_years) == expected


def test_reversed_range_from_llm_is_reordered() -> None:
    exp = ExperienceRequirement(min_years=6, max_years=4)
    assert (exp.min_years, exp.max_years) == (4, 6)
