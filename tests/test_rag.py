"""Unit tests for the RAG building blocks: chunking, retrieval helpers, citations, match summaries."""

import uuid
from datetime import date

import pytest
from pydantic import ValidationError

from app.schemas.assistant import AskRequest, LLMAnswer
from app.schemas.job_description import JobDescriptionData
from app.schemas.resume import ResumeData
from app.services.matching.engine import compute_match
from app.services.matching.semantic import SemanticIndex
from app.services.rag.assistant import NOT_IN_DOCUMENTS_ANSWER, build_prompt, verify_answer
from app.services.rag.chunking import chunk_text, embedding_text, is_heading, split_sections
from app.services.rag.match_context import summarize_match
from app.services.rag.retriever import RetrievedChunk, fuse_rankings, keyword_query
from tests.factories import SAMPLE_JOB_DATA, SAMPLE_JOB_DESCRIPTION, SAMPLE_RESUME_DATA, SAMPLE_RESUME_TEXT

# ---------- chunking ----------


@pytest.mark.parametrize(
    "line",
    ["EXPERIENCE", "PROFESSIONAL SUMMARY", "Responsibilities", "Nice to have", "What you'll bring:", "Skills:"],
)
def test_headings(line: str) -> None:
    assert is_heading(line)


@pytest.mark.parametrize(
    "line",
    [
        "",
        "- Built REST APIs with FastAPI.",
        "Python, FastAPI, Django, PostgreSQL",
        "AWS",  # a lone acronym is a skill, not a heading
        "Backend developer with 3 years of experience building REST APIs and data pipelines.",
        "Jun 2022 - Present",
    ],
)
def test_non_headings(line: str) -> None:
    assert not is_heading(line)


def test_resume_chunks_follow_sections_verbatim() -> None:
    chunks = chunk_text(SAMPLE_RESUME_TEXT, chunk_size=800, chunk_overlap=100)
    assert [c.section for c in chunks] == [
        None, "PROFESSIONAL SUMMARY", "SKILLS", "EXPERIENCE", "EDUCATION", "PROJECTS", "CERTIFICATIONS",
    ]  # fmt: skip
    assert [c.index for c in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert chunk.content in SAMPLE_RESUME_TEXT  # citations must quote the document exactly
    experience = chunks[3].content
    assert "Acme Analytics" in experience and "BrightApps" in experience


def test_job_description_chunks() -> None:
    sections = [heading for heading, _ in split_sections(SAMPLE_JOB_DESCRIPTION)]
    assert sections == [None, "About the role", "Responsibilities", "Requirements", "Nice to have", "Education"]


def test_long_section_is_split_within_size_at_paragraphs() -> None:
    roles = "\n\n".join(f"Engineer {i} - Company {i}\n- Built service number {i} in Python for many users." for i in range(20))
    chunks = chunk_text("EXPERIENCE\n" + roles, chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 1
    assert all(len(c.content) <= 300 for c in chunks)
    assert all(c.section == "EXPERIENCE" for c in chunks)
    assert all(c.content.startswith("Engineer") for c in chunks)  # cut between roles, not mid-role


def test_empty_text_has_no_chunks() -> None:
    assert chunk_text("  \n\n ", chunk_size=800, chunk_overlap=100) == []


def test_embedding_text_labels_the_source() -> None:
    chunk = chunk_text(SAMPLE_JOB_DESCRIPTION, chunk_size=800, chunk_overlap=100)[-1]
    assert embedding_text("job_description", chunk).startswith("Job description - Education\n")
    header = chunk_text(SAMPLE_JOB_DESCRIPTION, chunk_size=800, chunk_overlap=100)[0]
    assert embedding_text("job_description", header).startswith("Job description - Job title, company and location\n")


# ---------- retrieval helpers ----------


def test_keyword_query_only_uses_plain_words() -> None:
    assert keyword_query("What's my PostgreSQL experience?") == "what | my | postgresql | experience"
    assert keyword_query("x'); DROP TABLE users; -- & | !") == "drop | table | users"
    assert keyword_query("? !") is None


def test_reciprocal_rank_fusion_rewards_agreement() -> None:
    a, b, c = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    # b is 2nd in both rankings and beats a (1st in one ranking only).
    assert fuse_rankings([a, b, c], [b, c]) == [b, c, a]
    assert fuse_rankings([], []) == []


# ---------- prompt and citations ----------


def _chunk(content: str, section: str = "EXPERIENCE") -> RetrievedChunk:
    return RetrievedChunk(uuid.uuid4(), "resume", uuid.uuid4(), "Resume: cv.pdf", section, content, 0.7)


def test_prompt_numbers_and_delimits_sources() -> None:
    prompt = build_prompt("What did I build?", [_chunk("Built APIs."), _chunk("Expense Tracker", "PROJECTS")])
    assert "[1] Resume: cv.pdf - EXPERIENCE\n<<<\nBuilt APIs.\n>>>" in prompt
    assert "[2] Resume: cv.pdf - PROJECTS" in prompt
    assert prompt.endswith("Question: What did I build?")


def test_invalid_citations_are_removed() -> None:
    answer = LLMAnswer(answer="You built APIs [1] and a game [7].", cited_sources=[1, 7], insufficient_context=False)
    verified = verify_answer(answer, source_count=2)
    assert verified.text == "You built APIs [1] and a game."
    assert verified.cited == [1]
    assert not verified.insufficient_context and verified.warnings == []


def test_citations_found_only_in_text_are_kept() -> None:
    answer = LLMAnswer(answer="See [2].", cited_sources=[], insufficient_context=False)
    assert verify_answer(answer, source_count=3).cited == [2]


def test_uncited_answer_is_withheld() -> None:
    # e.g. the model answering from general knowledge instead of the user's documents
    answer = LLMAnswer(answer="The capital of France is Paris.", cited_sources=[], insufficient_context=False)
    verified = verify_answer(answer, source_count=3)
    assert verified.text == NOT_IN_DOCUMENTS_ANSWER
    assert verified.insufficient_context and verified.cited == []
    assert verified.warnings
    # Citing only sources that don't exist counts as uncited.
    made_up = LLMAnswer(answer="Paris [9].", cited_sources=[9], insufficient_context=False)
    assert verify_answer(made_up, source_count=3).text == NOT_IN_DOCUMENTS_ANSWER


def test_insufficient_context_without_a_real_sentence_gets_a_fallback() -> None:
    answer = LLMAnswer(answer="insufficient_context", cited_sources=[], insufficient_context=True)
    verified = verify_answer(answer, source_count=3)
    assert verified.text == NOT_IN_DOCUMENTS_ANSWER
    assert verified.warnings == []
    explained = LLMAnswer(answer="The job description does not mention a salary.", cited_sources=[], insufficient_context=True)
    assert verify_answer(explained, source_count=3).text == "The job description does not mention a salary."


# ---------- request validation ----------


def test_question_whitespace_is_normalized() -> None:
    assert AskRequest(question="  What   is\nmy degree? ").question == "What is my degree?"
    with pytest.raises(ValidationError):
        AskRequest(question="   a    ")
    with pytest.raises(ValidationError):
        AskRequest(question="x" * 1001)


# ---------- match analysis source ----------


def test_match_summary_states_the_engine_results() -> None:
    result = compute_match(
        ResumeData.model_validate(SAMPLE_RESUME_DATA),
        SAMPLE_RESUME_TEXT,
        JobDescriptionData.model_validate(SAMPLE_JOB_DATA),
        SAMPLE_JOB_DESCRIPTION,
        SemanticIndex.unavailable(),
        today=date(2026, 12, 17),
    )
    summary = summarize_match(result)
    assert f"Overall match score: {result.overall_score}/100" in summary
    assert "Missing skills: Redis (mandatory), CI/CD (mandatory), Kubernetes (preferred)." in summary
    assert "4.5 years in roles relevant to this job, 5.3 years in total; the job requires 4+ years." in summary
