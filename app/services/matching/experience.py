"""Compute years of professional experience from the free-text dates in a resume."""

import re
from dataclasses import dataclass
from datetime import date

from app.schemas.resume import ExperienceItem

_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}  # fmt: skip
_PRESENT_WORDS = ("present", "current", "now", "till date", "to date", "today", "ongoing")

_MONTH_NAME_YEAR = re.compile(r"\b([a-z]{3,9})\.?,?\s*'?(\d{4}|\d{2})\b")
_NUMERIC_MONTH_YEAR = re.compile(r"\b(\d{1,2})\s*[/.-]\s*(\d{4})\b")
_YEAR_MONTH = re.compile(r"\b(\d{4})\s*[/.-]\s*(\d{1,2})\b")
_YEAR = re.compile(r"\b(19\d{2}|20\d{2})\b")


@dataclass(frozen=True)
class RoleDuration:
    item: ExperienceItem
    start: tuple[int, int] | None  # (year, month)
    end: tuple[int, int] | None
    months: int | None


def parse_month(value: str | None, today: date) -> tuple[int, int] | None:
    """Parse resume date text ("Jun 2022", "06/2022", "2022-06", "2022", "Present") to (year, month)."""
    if not value:
        return None
    text = value.strip().lower()
    if any(word in text for word in _PRESENT_WORDS):
        return today.year, today.month

    match = _MONTH_NAME_YEAR.search(text)
    if match and match.group(1)[:3] in _MONTHS:
        year = int(match.group(2))
        year = year + 2000 if year < 100 else year
        return year, _MONTHS[match.group(1)[:3]]
    match = _NUMERIC_MONTH_YEAR.search(text)
    if match and 1 <= int(match.group(1)) <= 12:
        return int(match.group(2)), int(match.group(1))
    match = _YEAR_MONTH.search(text)
    if match and 1 <= int(match.group(2)) <= 12:
        return int(match.group(1)), int(match.group(2))
    match = _YEAR.search(text)
    if match:
        return int(match.group(1)), 1  # only a year is known: count from January
    return None


def role_duration(item: ExperienceItem, today: date) -> RoleDuration:
    start = parse_month(item.start_date, today)
    end = parse_month(item.end_date, today) if item.end_date else None
    months = None
    if start and end and end >= start:
        months = (end[0] - start[0]) * 12 + (end[1] - start[1])
    return RoleDuration(item=item, start=start, end=end, months=months)


def total_experience_years(durations: list[RoleDuration]) -> float | None:
    """Total years across roles, counting overlapping periods only once. None if no role has dates."""
    intervals = sorted(
        (d.start[0] * 12 + d.start[1], d.end[0] * 12 + d.end[1])
        for d in durations
        if d.start and d.end and d.months is not None
    )
    if not intervals:
        return None

    total = 0
    current_start, current_end = intervals[0]
    for start, end in intervals[1:]:
        if start <= current_end:  # overlapping or adjacent roles
            current_end = max(current_end, end)
        else:
            total += current_end - current_start
            current_start, current_end = start, end
    total += current_end - current_start
    return round(total / 12, 1)
