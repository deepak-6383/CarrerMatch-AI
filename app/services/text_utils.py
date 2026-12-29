"""Text helpers shared by resume parsing, job description analysis and (later) matching."""

import logging
import re
import unicodedata

logger = logging.getLogger(__name__)


def clean_text(raw: str) -> str:
    """Normalize extracted or pasted text so it is safe to store and easy for the LLM to read."""
    # NFKC turns PDF ligatures (e.g. 'ﬁ') and full-width characters into plain text.
    text = unicodedata.normalize("NFKC", raw)
    # PostgreSQL TEXT columns cannot store NUL bytes.
    text = text.replace("\x00", "")
    lines = [re.sub(r"[ \t ]+", " ", line).strip() for line in text.splitlines()]
    text = "\n".join(lines)
    # Collapse 3+ newlines into a single blank line.
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def normalize_term(value: str) -> str:
    """Lowercase and turn separators into single spaces, keeping '+' and '#' (C++, C#)."""
    return re.sub(r"[^a-z0-9+#]+", " ", value.lower()).strip()


# Words that describe a skill without being part of it: "Good communication skills" -> "communication".
_GENERIC_SKILL_WORDS = frozenset(
    "skill skills good strong excellent solid proven knowledge of in with and experience experienced "
    "hands on proficiency proficient familiarity familiar understanding working basic advanced".split()
)


def core_words(term: str) -> list[str]:
    """The meaningful words of a skill name, in order, for comparing differently phrased skills."""
    return [t for t in normalize_term(term).split() if t not in _GENERIC_SKILL_WORDS]


def line_containing(text: str, span: str, max_chars: int = 220) -> str | None:
    """The (trimmed) line of `text` in which `span` occurs, to show as evidence."""
    index = text.find(span)
    if index < 0:
        return None
    start = text.rfind("\n", 0, index) + 1
    end = text.find("\n", index)
    line = text[start : end if end >= 0 else len(text)].strip(" -•*\t")
    return line if len(line) <= max_chars else line[: max_chars - 1] + "…"


def dedupe_terms(items: list[str]) -> list[str]:
    """Remove empty and duplicate terms (case/punctuation-insensitive), keeping the first spelling."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        key = normalize_term(item)
        if key and key not in seen:
            seen.add(key)
            result.append(item.strip())
    return result


# A term must not be glued to letters/digits on either side: "React" must not match "Reactive".
_START = r"(?<![a-z0-9])"
_END = r"(?![a-z0-9])"


class TextIndex:
    """A source text, prepared for "where is this term mentioned?" lookups."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.lower = text.lower()
        self.digits = re.sub(r"\D", "", text)

    def find(self, term: str) -> str | None:
        """Return the term exactly as it is spelled in the text, or None if it is not there.

        Tried in order:
          1. the term as written ("Senior Backend Engineer (Python)"),
          2. the same words with any separators ("REST APIs" vs "REST-APIs"),
          3. the same letters with small separators ("NodeJS" vs "Node.js").
        Step 3 only applies to terms of 4+ characters, so short ones like "Go" or "R"
        cannot match by accident inside other words.
        """
        stripped = term.strip()
        normalized = normalize_term(stripped)
        if not normalized:
            return None

        patterns = [
            _START + re.escape(stripped) + _END,
            _START + r"[^a-z0-9+#]+".join(map(re.escape, normalized.split())) + _END,
        ]
        compact = normalized.replace(" ", "")
        if len(compact) >= 4:
            patterns.append(_START + r"[^a-z0-9+#\n]{0,2}".join(map(re.escape, compact)) + _END)

        for pattern in patterns:
            match = re.search(pattern, self.text, re.IGNORECASE)
            if match:
                return match.group(0)
        return None

    def contains_term(self, term: str) -> bool:
        return self.find(term) is not None


def ground_terms(terms: list[str], index: TextIndex, label: str) -> list[str]:
    """Keep only terms mentioned in the source text, spelled exactly as the source spells them.

    This is the main defence against LLM hallucination for skill-like lists. Using the
    source spelling also repairs small LLM glitches (e.g. "Fast:API" -> "FastAPI").
    """
    unique = dedupe_terms(terms)
    found = [span for span in (index.find(t) for t in unique) if span is not None]
    if len(found) < len(unique):
        logger.info("Grounding removed %d %s not found in the source text", len(unique) - len(found), label)
    return dedupe_terms(found)  # two LLM spellings may map to the same source spelling


def ground_phrase(value: str | None, index: TextIndex) -> str | None:
    """Ground a single value such as a job title or company name (None if not in the text)."""
    return index.find(value) if value else None


# ---------- grounding checks for AI-written text ----------

_PLACEHOLDER = re.compile(r"\[[^\]]{1,40}\]")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def normalize_sentence(text: str) -> str:
    """Lowercase, collapse whitespace and trim bullets/periods, to compare quoted sentences."""
    return re.sub(r"\s+", " ", text.strip().lower().strip("-•*· ."))


def unsupported_numbers(text: str, source_text: str) -> list[str]:
    """Numbers in `text` (outside [placeholders]) that do not appear anywhere in `source_text`.

    Used to catch AI output that invents metrics; unknown numbers must be placeholders like "[X%]".
    """
    known = set(_NUMBER.findall(source_text))
    return [n for n in _NUMBER.findall(_PLACEHOLDER.sub(" ", text)) if n not in known]


def is_quoted_from(quote: str, source_text: str) -> bool:
    """True if `quote` (ignoring case, spacing and edge punctuation) appears in `source_text`."""
    needle = normalize_sentence(quote).strip("\"'“”")
    return bool(needle) and needle in normalize_sentence(source_text)
