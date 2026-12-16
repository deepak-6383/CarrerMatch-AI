"""Keep AI-extracted job requirements grounded in the job description text.

The matching engine (Phase 4) scores resumes against these requirements, so a
hallucinated "required skill" would unfairly lower a candidate's score.
"""

import logging
import re

from app.schemas.job_description import ExperienceRequirement, JobDescriptionData
from app.services.text_utils import TextIndex, dedupe_terms, ground_phrase, ground_terms, normalize_term

logger = logging.getLogger(__name__)

# "3+ years", "3-5 years", "2 to 4 yrs", "1.5 years"
YEARS_RE = re.compile(
    r"(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:(?:-|–|to)\s*(\d{1,2}(?:\.\d)?)\s*\+?\s*)?(?:years?|yrs?)\b",
    re.IGNORECASE,
)


def _number_in_text(value: float, text: str) -> bool:
    number = f"{value:g}"  # 3.0 -> "3", 1.5 -> "1.5"
    return re.search(rf"(?<![\d.]){re.escape(number)}(?![\d])", text) is not None


def _mentions_experience_nearby(line: str, start: int, end: int) -> bool:
    """True if "experience" is within the same sentence, just before or after the match.

    Accepts "3+ years of experience" and "Experience: 2 years", but not
    "10 years of history. No experience required."
    """
    after = line[end : end + 40].split(".")[0].lower()
    before = line[max(0, start - 25) : start].split(".")[-1].lower()
    return "experience" in after or "experience" in before


def _years_from_text(text: str) -> tuple[float | None, float | None]:
    """Find the first "N years" phrase that refers to experience."""
    for line in text.splitlines():
        for match in YEARS_RE.finditer(line):
            if _mentions_experience_nearby(line, match.start(), match.end()):
                low = float(match.group(1))
                high = float(match.group(2)) if match.group(2) else None
                return low, high
    return None, None


def _ground_experience(exp: ExperienceRequirement, text: str) -> ExperienceRequirement:
    min_years = exp.min_years if exp.min_years is not None and _number_in_text(exp.min_years, text) else None
    max_years = exp.max_years if exp.max_years is not None and _number_in_text(exp.max_years, text) else None
    if min_years is None:
        min_years, regex_max = _years_from_text(text)
        max_years = max_years if max_years is not None else regex_max
    if min_years is not None and max_years is not None and max_years < min_years:
        max_years = None
    if (min_years, max_years) != (exp.min_years, exp.max_years):
        logger.info("Grounding adjusted experience years %s-%s -> %s-%s", exp.min_years, exp.max_years, min_years, max_years)
    return exp.model_copy(update={"min_years": min_years, "max_years": max_years})


# Real skill names are short ("Python", "REST APIs", "CI/CD pipelines"). Longer entries are
# requirement sentences, which belong in technical_qualifications, not in skill lists.
MAX_SKILL_WORDS = 4


def _is_skill_name(value: str) -> bool:
    return len(value.split()) <= MAX_SKILL_WORDS


def ground_job_description(data: JobDescriptionData, text: str) -> JobDescriptionData:
    """Return a copy of `data` where verifiable fields are checked against `text`."""
    index = TextIndex(text)

    sentences = [s for s in data.mandatory_skills + data.preferred_skills if not _is_skill_name(s)]
    if sentences:
        logger.info("Moved %d sentence-like skill entries to technical_qualifications", len(sentences))
    data = data.model_copy(
        update={
            "mandatory_skills": [s for s in data.mandatory_skills if _is_skill_name(s)],
            "preferred_skills": [s for s in data.preferred_skills if _is_skill_name(s)],
            "technical_qualifications": dedupe_terms(data.technical_qualifications + sentences),
        }
    )

    mandatory = ground_terms(data.mandatory_skills, index, "mandatory skills")
    mandatory_keys = {normalize_term(s) for s in mandatory}
    # A skill listed as both required and preferred is required.
    preferred = [
        s for s in ground_terms(data.preferred_skills, index, "preferred skills") if normalize_term(s) not in mandatory_keys
    ]

    return data.model_copy(
        update={
            "job_title": ground_phrase(data.job_title, index),
            "company_name": ground_phrase(data.company_name, index),
            "experience": _ground_experience(data.experience, text),
            "mandatory_skills": mandatory,
            "preferred_skills": preferred,
        }
    )
