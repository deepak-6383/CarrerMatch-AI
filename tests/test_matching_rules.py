"""Unit tests for the deterministic matching rules: dates, degree levels, skills."""

from datetime import date

import pytest

from app.schemas.match import SkillMatch
from app.schemas.resume import EducationItem, ExperienceItem
from app.services.matching.education import DegreeLevel, detect_level, highest_candidate_level, required_level
from app.services.matching.experience import parse_month, role_duration, total_experience_years
from app.services.matching.semantic import SemanticIndex, cosine
from app.services.matching.skills import ResumeSkill, match_skill, skill_key, skills_score
from app.services.text_utils import TextIndex

TODAY = date(2026, 12, 17)


# ---------- experience dates ----------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("Jun 2022", (2022, 6)),
        ("June 2022", (2022, 6)),
        ("Sept. 2021", (2021, 9)),
        ("Jan '20", (2020, 1)),
        ("06/2022", (2022, 6)),
        ("2022-06", (2022, 6)),
        ("2019", (2019, 1)),
        ("Present", (2026, 12)),
        ("Till date", (2026, 12)),
        ("sometime", None),
        (None, None),
    ],
)
def test_parse_month(value: str | None, expected: tuple[int, int] | None) -> None:
    assert parse_month(value, TODAY) == expected


def _role(start: str | None, end: str | None) -> ExperienceItem:
    return ExperienceItem(job_title="Engineer", start_date=start, end_date=end)


def test_total_experience_merges_overlapping_roles() -> None:
    durations = [
        role_duration(_role("Jan 2020", "Dec 2021"), TODAY),  # 23 months
        role_duration(_role("Jun 2021", "Jun 2022"), TODAY),  # overlaps the first
    ]
    assert total_experience_years(durations) == 2.4  # Jan 2020 - Jun 2022 = 29 months


def test_total_experience_ignores_undated_and_reversed_roles() -> None:
    durations = [
        role_duration(_role("Jan 2024", "Jan 2025"), TODAY),
        role_duration(_role(None, None), TODAY),
        role_duration(_role("2025", "2023"), TODAY),
    ]
    assert total_experience_years(durations) == 1.0
    assert total_experience_years([role_duration(_role(None, None), TODAY)]) is None


# ---------- education levels ----------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("B.Tech", DegreeLevel.BACHELOR),
        ("B.E. Computer Science", DegreeLevel.BACHELOR),
        ("M.Sc. Data Science", DegreeLevel.MASTER),
        ("Master's degree in Statistics", DegreeLevel.MASTER),
        ("Ph.D. in Machine Learning", DegreeLevel.DOCTORATE),
        ("Diploma in Electronics", DegreeLevel.DIPLOMA),
        ("A degree in Computer Science", DegreeLevel.BACHELOR),
        ("Higher Secondary Certificate", None),
    ],
)
def test_detect_level(text: str, expected: DegreeLevel | None) -> None:
    assert detect_level(text) == expected


def test_required_level_is_the_lowest_acceptable() -> None:
    assert required_level(["Bachelor's or Master's degree in CS"]) == DegreeLevel.BACHELOR
    assert required_level(["Master's degree in Statistics"]) == DegreeLevel.MASTER
    assert required_level(["Strong analytical thinking"]) is None


def test_highest_candidate_level() -> None:
    education = [
        EducationItem(degree="B.Tech", field_of_study="Computer Science"),
        EducationItem(degree="M.Tech", field_of_study="AI"),
        EducationItem(degree="Class XII"),
    ]
    level, item = highest_candidate_level(education)
    assert level == DegreeLevel.MASTER
    assert item is not None and item.degree == "M.Tech"


# ---------- skills ----------


class StubSemantic(SemanticIndex):
    """Semantic index with fixed similarities, for testing rules without embeddings."""

    def __init__(self, pairs: dict[tuple[str, str], float] | None = None, default: float = 0.3) -> None:
        super().__init__({"_": [1.0]}, {"_": [1.0]})
        self._pairs = pairs or {}
        self._default = default

    def similarity(self, query: str, document: str) -> float | None:
        return self._pairs.get((query, document), self._default)


def _match(skill: str, pool: list[str], text: str = "", semantic: SemanticIndex | None = None) -> SkillMatch:
    return match_skill(
        skill,
        "mandatory",
        [ResumeSkill(name, "Skills section") for name in pool],
        text,
        TextIndex(text),
        semantic or SemanticIndex.unavailable(),
    )


def test_skill_key_aliases() -> None:
    assert skill_key("Postgres") == skill_key("PostgreSQL")
    assert skill_key("K8s") == skill_key("Kubernetes")
    assert skill_key("React.js") == skill_key("React")
    assert skill_key("Java") != skill_key("JavaScript")


def test_skill_matched_via_synonym() -> None:
    result = _match("Postgres", ["PostgreSQL"])
    assert result.status == "matched"
    assert result.resume_evidence == "Skills section: PostgreSQL"


def test_skill_matched_in_resume_text_with_evidence_line() -> None:
    text = "EXPERIENCE\n- Cached hot paths with Redis to cut latency.\n"
    result = _match("Redis", ["Python"], text)
    assert result.status == "matched"
    assert result.resume_evidence == "Cached hot paths with Redis to cut latency."


def test_skill_is_not_matched_inside_another_word() -> None:
    assert _match("Java", ["JavaScript"], "Built UIs in JavaScript.").status == "missing"


def test_skill_partial_when_one_name_contains_the_other() -> None:
    result = _match("Docker", ["Docker Compose"])
    assert result.status == "partial"
    assert result.related_resume_skill == "Docker Compose"


def test_skill_partial_only_at_high_semantic_similarity() -> None:
    semantic = StubSemantic({("Message queues", "RabbitMQ"): 0.8})
    result = _match("Message queues", ["RabbitMQ"], semantic=semantic)
    assert result.status == "partial"
    assert result.related_resume_skill == "RabbitMQ"
    assert result.similarity == 0.8
    assert _match("Kafka", ["RabbitMQ"], semantic=StubSemantic(default=0.7)).status == "missing"


def test_skills_score_weights_mandatory_double() -> None:
    def m(importance: str, status: str) -> SkillMatch:
        return SkillMatch(skill="x", importance=importance, status=status)  # type: ignore[arg-type]

    # mandatory: 1 matched + 1 missing (earned 1 of 2); preferred: 1 partial (0.25 of 0.5)
    assert skills_score([m("mandatory", "matched"), m("mandatory", "missing"), m("preferred", "partial")]) == 0.5
    assert skills_score([]) is None


# ---------- similarity ----------


def test_cosine_and_semantic_index() -> None:
    assert cosine([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert cosine([1.0, 0.0], [0.0, 1.0]) == 0.0
    index = SemanticIndex({"q": [1.0, 0.0]}, {"a": [1.0, 0.0], "b": [0.6, 0.8]})
    assert index.available
    assert index.best_match("q", ["a", "b"]) == ("a", 1.0)
    assert index.similarity("q", "unknown") is None
    assert not SemanticIndex.unavailable().available
