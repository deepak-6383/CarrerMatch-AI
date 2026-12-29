"""Topics that need more preparation, derived in code from evaluated answers and the job's skill gaps."""

from collections.abc import Sequence
from dataclasses import dataclass

from app.schemas.interview import CATEGORY_LABELS, AnswerEvaluation, PrepTopic
from app.services.text_utils import normalize_term

MAX_TOPICS = 10
LOW_SCORE = 50
GOOD_SCORE = 70
_PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}


@dataclass
class AnsweredQuestion:
    category: str
    focus: str
    evaluation: AnswerEvaluation


def build_prep_topics(answered: Sequence[AnsweredQuestion], skill_gaps: Sequence[str]) -> list[PrepTopic]:
    topics: list[PrepTopic] = []
    for item in answered:
        evaluation = item.evaluation
        unmet = [c.criterion for c in evaluation.criteria if c.status != "met"][:2]
        if evaluation.score < GOOD_SCORE:
            reason = f"Scored {evaluation.score}/100 on a {CATEGORY_LABELS.get(item.category, item.category).lower()} question."
            if unmet:
                reason += " Work on: " + "; ".join(unmet) + "."
            topics.append(
                PrepTopic(topic=item.focus, reason=reason, priority="high" if evaluation.score < LOW_SCORE else "medium", source="answer")
            )
        elif unmet:
            topics.append(PrepTopic(topic=item.focus, reason="Not fully covered: " + "; ".join(unmet) + ".", priority="low", source="answer"))
    for skill in skill_gaps:
        topics.append(
            PrepTopic(
                topic=skill,
                reason="Required by the job but not found in your resume. Expect questions on it.",
                priority="high",
                source="skill_gap",
            )
        )

    # One entry per topic: keep the most important.
    best: dict[str, PrepTopic] = {}
    for topic in sorted(topics, key=lambda t: _PRIORITY_ORDER[t.priority]):
        best.setdefault(normalize_term(topic.topic), topic)
    return list(best.values())[:MAX_TOPICS]
