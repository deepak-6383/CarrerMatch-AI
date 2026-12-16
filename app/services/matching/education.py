"""Compare degree levels between job requirements and the resume."""

import re
from enum import IntEnum

from app.schemas.resume import EducationItem


class DegreeLevel(IntEnum):
    DIPLOMA = 1
    BACHELOR = 2
    MASTER = 3
    DOCTORATE = 4


# Matched against lowercased text with dots removed ("B.Tech" -> "btech", "M.Sc." -> "msc").
_LEVEL_PATTERNS: list[tuple[DegreeLevel, re.Pattern[str]]] = [
    (DegreeLevel.DOCTORATE, re.compile(r"\b(phd|doctorate|doctoral|dphil)\b")),
    (DegreeLevel.MASTER, re.compile(r"\b(masters?|mtech|msc|mba|mca|ms|me|ma|mphil|postgraduate|pg)\b")),
    (DegreeLevel.BACHELOR, re.compile(r"\b(bachelors?|btech|bsc|bca|bba|be|bs|ba|undergraduate)\b")),
    (DegreeLevel.DIPLOMA, re.compile(r"\b(diploma|associate)\b")),
]
# Generic words count as a bachelor's degree only when no specific degree is named:
# "a degree in CS" -> bachelor, but "Master's degree" -> master.
_GENERIC_DEGREE = re.compile(r"\b(degree|graduate|graduation)\b")


def _levels_in(text: str) -> list[DegreeLevel]:
    normalized = re.sub(r"[.']", "", text.lower())
    found = [level for level, pattern in _LEVEL_PATTERNS if pattern.search(normalized)]
    if not found and _GENERIC_DEGREE.search(normalized):
        found = [DegreeLevel.BACHELOR]
    return found


def detect_level(text: str | None) -> DegreeLevel | None:
    """Highest degree level mentioned in `text`, or None."""
    levels = _levels_in(text) if text else []
    return max(levels) if levels else None


def required_level(requirements: list[str]) -> DegreeLevel | None:
    """The lowest level that satisfies the job ("Bachelor's or Master's" -> Bachelor)."""
    levels = [min(found) for found in map(_levels_in, requirements) if found]
    return min(levels) if levels else None


def highest_candidate_level(education: list[EducationItem]) -> tuple[DegreeLevel | None, EducationItem | None]:
    best: tuple[DegreeLevel | None, EducationItem | None] = (None, None)
    for item in education:
        level = detect_level(" ".join(filter(None, [item.degree, item.field_of_study])))
        if level is not None and (best[0] is None or level > best[0]):
            best = (level, item)
    return best
