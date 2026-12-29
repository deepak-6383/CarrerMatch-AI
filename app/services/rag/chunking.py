"""Split resumes and job descriptions into meaningful, citable chunks.

Two steps:
1. Section split: cut the text at headings ("EXPERIENCE", "Requirements", "Nice to have:"),
   so a chunk is about one topic and knows which section it came from.
2. Size split: a section longer than `chunk_size` is cut by LangChain's
   RecursiveCharacterTextSplitter, preferring paragraph, then line, then sentence boundaries.
Chunk text is copied verbatim from the document, so citations show exactly what was written.
"""

import re
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

# Common resume and job description headings (lowercase, without a trailing colon).
KNOWN_HEADINGS = frozenset(
    {
        # resumes
        "summary", "professional summary", "profile", "professional profile", "career objective", "objective",
        "about me", "skills", "technical skills", "key skills", "core competencies", "experience",
        "work experience", "professional experience", "employment history", "work history", "internships",
        "internship", "education", "academic background", "projects", "personal projects", "academic projects",
        "certifications", "certificates", "achievements", "awards", "publications", "languages", "interests",
        "volunteering", "leadership",
        # job descriptions
        "about the role", "about the job", "about us", "about the company", "who we are", "the role", "role",
        "job description", "responsibilities", "key responsibilities", "your responsibilities", "what you'll do",
        "what you will do", "requirements", "qualifications", "minimum qualifications", "basic qualifications",
        "preferred qualifications", "must have", "must-have", "nice to have", "nice-to-have", "good to have",
        "bonus points", "what we offer", "benefits", "perks", "how to apply", "who you are",
    }
)  # fmt: skip
MAX_HEADING_CHARS = 50
_LETTER = re.compile(r"[A-Za-z]")


@dataclass(frozen=True)
class TextChunk:
    index: int
    section: str | None  # heading the chunk belongs to; None for text before the first heading
    content: str


def is_heading(line: str) -> bool:
    text = line.strip()
    if not text or len(text) > MAX_HEADING_CHARS or text.endswith((".", ",")) or text.startswith(("-", "•", "*")):
        return False
    normalized = text.rstrip(":").strip().lower()
    if normalized in KNOWN_HEADINGS:
        return True
    letters = _LETTER.findall(text)
    words = normalized.split()
    # ALL-CAPS lines of 2-5 words ("WORK EXPERIENCE", "OPEN SOURCE CONTRIBUTIONS").
    if len(letters) >= 3 and text.upper() == text and 2 <= len(words) <= 5:
        return True
    # Short label lines ending in a colon ("What you'll bring:").
    return text.endswith(":") and 1 <= len(words) <= 5


def split_sections(text: str) -> list[tuple[str | None, str]]:
    """[(heading, body)] in document order; empty sections are dropped."""
    sections: list[tuple[str | None, list[str]]] = [(None, [])]
    for line in text.splitlines():
        if is_heading(line):
            sections.append((line.strip().rstrip(":").strip(), []))
        else:
            sections[-1][1].append(line)
    return [(heading, body) for heading, lines in sections if (body := "\n".join(lines).strip())]


def chunk_text(text: str, *, chunk_size: int, chunk_overlap: int) -> list[TextChunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=min(chunk_overlap, chunk_size // 2),
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
        keep_separator="end",  # sentences keep their full stop
    )
    chunks: list[TextChunk] = []
    for heading, body in split_sections(text):
        pieces = [body] if len(body) <= chunk_size else splitter.split_text(body)
        for piece in pieces:
            if piece := piece.strip():
                chunks.append(TextChunk(index=len(chunks), section=heading, content=piece))
    return chunks


# What the text before the first heading usually contains.
HEADER_LABELS = {
    "resume": "Name and contact details",
    "job_description": "Job title, company and location",
}


def section_label(document_type: str, section: str | None) -> str:
    return section or HEADER_LABELS.get(document_type, "Header")


def embedding_text(document_type: str, chunk: TextChunk) -> str:
    """Text that is embedded: the chunk plus where it comes from, which helps retrieval
    ("education requirements" should find the Education section of a job description)."""
    label = "Resume" if document_type == "resume" else "Job description"
    return f"{label} - {section_label(document_type, chunk.section)}\n{chunk.content}"
