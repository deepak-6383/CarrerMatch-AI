from app.schemas.resume import ContactInfo, ProjectItem, ResumeData, Skills
from app.services.resume.grounding import ground_resume_data
from tests.factories import SAMPLE_RESUME_TEXT


def _ground(**fields: object) -> ResumeData:
    return ground_resume_data(ResumeData(**fields), SAMPLE_RESUME_TEXT)


def test_hallucinated_technical_skills_are_removed() -> None:
    data = _ground(skills=Skills(technical=["Python", "Kubernetes", "FastAPI", "Rust"]))
    assert data.skills.technical == ["Python", "FastAPI"]


def test_spelling_variants_are_kept_in_the_resume_spelling() -> None:
    # The resume says "NodeJS" and "PostgreSQL".
    data = _ground(skills=Skills(technical=["Node.js", "postgresql"]))
    assert data.skills.technical == ["NodeJS", "PostgreSQL"]


def test_short_skill_does_not_match_inside_other_words() -> None:
    # "Go" and "R" are not words in the resume; letters inside other words must not count.
    data = _ground(skills=Skills(technical=["Go", "R"]))
    assert data.skills.technical == []


def test_duplicates_are_removed_case_insensitively() -> None:
    data = _ground(skills=Skills(technical=["Python", "python", "PYTHON"], soft=["Communication", "communication"]))
    assert data.skills.technical == ["Python"]
    assert data.skills.soft == ["Communication"]


def test_soft_skills_are_not_filtered() -> None:
    data = _ground(skills=Skills(soft=["Problem solving"]))  # demonstrated, not literally written
    assert data.skills.soft == ["Problem solving"]


def test_hallucinated_email_is_replaced_with_real_one() -> None:
    data = _ground(contact=ContactInfo(email="priya@gmail.com"))
    assert data.contact.email == "priya.sharma.dev@example.com"


def test_missing_phone_is_recovered_and_year_ranges_are_ignored() -> None:
    data = _ground(contact=ContactInfo(phone=None))
    assert data.contact.phone == "+91 98765 43210"


def test_links_are_grounded_and_profile_links_detected() -> None:
    data = _ground(contact=ContactInfo(links=["https://linkedin.com/in/priya-sharma-dev", "https://fake.dev/priya"]))
    assert "https://fake.dev/priya" not in data.contact.links
    assert any("github.com/priyasharma-dev" in link for link in data.contact.links)
    assert len(data.contact.links) == 2  # LinkedIn (deduplicated) + GitHub


def test_project_technologies_are_grounded() -> None:
    data = _ground(projects=[ProjectItem(name="Expense Tracker", technologies=["Django", "MongoDB"])])
    assert data.projects[0].technologies == ["Django"]


def test_project_technologies_are_filled_from_description() -> None:
    data = _ground(
        skills=Skills(technical=["Python", "Django", "PostgreSQL", "React"]),
        projects=[
            ProjectItem(
                name="Expense Tracker",
                description="A personal finance app built with Django and PostgreSQL.",
                technologies=[],
            )
        ],
    )
    assert data.projects[0].technologies == ["Django", "PostgreSQL"]  # React is not in this description
