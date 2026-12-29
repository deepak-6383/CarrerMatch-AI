"""Resolve how the user referred to a document ("the Nimbus job", "my latest resume") to an
actual document. Deterministic: the LLM only extracts the words; matching them to real
documents is done here, and ambiguous references produce a question, never a guess.
"""

import re
import uuid
from dataclasses import dataclass, field

from app.services.agent.tools import DocumentInfo

_WORD = re.compile(r"[a-z0-9]+")
# Words that describe *which kind* of document, not *which* document.
_FILLER = frozenset(
    "a an the my me i this that these those one resume resumes cv cvs job jobs description descriptions jd "
    "posting position role roles offer opening vacancy pdf doc docx file for at of in with to from and or "
    "please saved uploaded current new latest newest recent most last oldest old first older previous".split()
)
_LATEST = frozenset({"latest", "newest", "recent", "last", "new", "current"})
_OLDEST = frozenset({"oldest", "first", "old", "older", "previous"})
# Words pointing back at something already discussed ("that job", "it", "the same one").
_ANAPHORA = frozenset({"that", "this", "it", "same", "there", "them"})


@dataclass(frozen=True)
class Resolution:
    document: DocumentInfo | None = None
    # Set when the reference could not be resolved to exactly one document.
    candidates: list[DocumentInfo] = field(default_factory=list)
    problem: str | None = None
    note: str | None = None  # an assumption made, shown to the user


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def resolve(
    reference: str | None,
    documents: list[DocumentInfo],
    *,
    kind_label: str,
    explicit_id: uuid.UUID | None = None,
    recent_id: uuid.UUID | None = None,
    read_only: bool = False,
    default_to_latest: bool = False,
) -> Resolution:
    """Find the one document the user meant.

    `documents` must be newest first. `recent_id` is the document the conversation was last
    about: it resolves "that job" / "it", and, for `read_only` requests, is used when no
    reference is given. `default_to_latest` allows using the most recent document when nothing
    else identifies one (fine for a read-only question about "my resume", never for deletes).
    """
    if explicit_id is not None:
        found = next((d for d in documents if d.id == explicit_id), None)
        if found is None:
            return Resolution(problem=f"The selected {kind_label} was not found.")
        return Resolution(document=found)

    if not documents:
        return Resolution(problem=f"You don't have any {kind_label}s yet.")

    words = _tokens(reference or "")
    keywords = words - _FILLER - _ANAPHORA
    if keywords:
        scores = [(len(keywords & _tokens(d.name)), d) for d in documents]
        best = max(score for score, _ in scores)
        if best == 0:
            return Resolution(
                candidates=documents,
                problem=f"I couldn't find a {kind_label} matching \"{reference}\".",
            )
        top = [d for score, d in scores if score == best]
        if len(top) == 1:
            return Resolution(document=top[0])
        return Resolution(candidates=top, problem=f"More than one {kind_label} matches \"{reference}\".")

    recent = next((d for d in documents if d.id == recent_id), None) if recent_id else None
    if recent is not None and (words & _ANAPHORA or (not words and read_only)):
        note = None if len(documents) == 1 else f"I assumed you mean {recent.name}, from our conversation."
        return Resolution(document=recent, note=note)

    if words & _LATEST:
        return Resolution(document=documents[0])
    if words & _OLDEST:
        return Resolution(document=documents[-1])
    if len(documents) == 1:
        return Resolution(document=documents[0])
    if default_to_latest:
        return Resolution(document=documents[0], note=f"I used your most recent {kind_label}, {documents[0].name}.")
    return Resolution(candidates=documents, problem=f"You have {len(documents)} {kind_label}s. Which one do you mean?")
