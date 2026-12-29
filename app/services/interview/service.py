"""AI Interview Preparation workflow (SOW Module 9): sessions, background question generation, answer evaluation."""

import logging
import time
import uuid
from datetime import UTC, datetime

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import joinedload, selectinload

from app.core.config import Settings
from app.core.exceptions import AppError, ConflictError, NotFoundError
from app.db.base import ParseStatus, utc_now
from app.db.models.interview import InterviewQuestion, InterviewSession
from app.db.models.job_description import JobDescription
from app.db.models.resume import Resume
from app.schemas.interview import (
    AnswerEvaluation,
    InterviewCreate,
    InterviewDetail,
    InterviewQuestionOut,
    InterviewSummary,
)
from app.schemas.job_description import JobDescriptionData
from app.schemas.resume import ResumeData
from app.services.agent.tools import AgentTools
from app.services.interview.evaluator import AnswerEvaluator
from app.services.interview.generator import QuestionGenerator
from app.services.interview.topics import AnsweredQuestion, build_prep_topics
from app.services.llm.exceptions import LLMError
from app.services.llm.ollama_client import OllamaClient
from app.services.parsing import PARSE_FAILURE_MESSAGES, STALE_PROCESSING_AFTER

logger = logging.getLogger(__name__)

GENERATING, READY, FAILED = "generating", "ready", "failed"
INTERRUPTED = "Question generation was interrupted (for example by a server restart). Please retry."
NO_USABLE_QUESTIONS = "The AI model did not produce usable questions. Please retry."

_WITH_ALL = (
    joinedload(InterviewSession.resume),
    joinedload(InterviewSession.job_description),
    selectinload(InterviewSession.questions),
)


def _evaluation(question: InterviewQuestion) -> AnswerEvaluation | None:
    return AnswerEvaluation.model_validate(question.evaluation) if question.evaluation else None


def to_summary(interview: InterviewSession) -> InterviewSummary:
    scores = [e.score for q in interview.questions if (e := _evaluation(q))]
    job = interview.job_description
    return InterviewSummary(
        id=interview.id,
        resume_id=interview.resume_id,
        job_description_id=interview.job_description_id,
        resume_filename=interview.resume.original_filename,
        job_title=job.job_title if job else None,
        company_name=job.company_name if job else None,
        status=interview.status,  # type: ignore[arg-type]  # guarded by a CHECK constraint
        error_message=interview.error_message,
        question_count=len(interview.questions),
        answered_count=sum(1 for q in interview.questions if q.answer),
        average_score=round(sum(scores) / len(scores)) if scores else None,
        created_at=interview.created_at,
        updated_at=interview.updated_at,
    )


def to_detail(interview: InterviewSession) -> InterviewDetail:
    answered = [
        AnsweredQuestion(category=q.category, focus=q.focus, evaluation=e) for q in interview.questions if (e := _evaluation(q))
    ]
    return InterviewDetail(
        **to_summary(interview).model_dump(),
        model=interview.model,
        skill_gaps=interview.skill_gaps,
        warnings=interview.warnings,
        questions=[InterviewQuestionOut.model_validate(q) for q in interview.questions],
        prep_topics=build_prep_topics(answered, interview.skill_gaps),
    )


def _is_actively_generating(interview: InterviewSession) -> bool:
    return interview.status == GENERATING and datetime.now(UTC) - interview.updated_at < STALE_PROCESSING_AFTER


class InterviewService:
    def __init__(self, session: AsyncSession, llm: OllamaClient, settings: Settings) -> None:
        self._session = session
        self._llm = llm
        self._settings = settings

    async def create(self, user_id: uuid.UUID, payload: InterviewCreate) -> InterviewSession:
        resume = await self._session.scalar(
            select(Resume).where(Resume.id == payload.resume_id, Resume.user_id == user_id)
        )
        if resume is None:
            raise NotFoundError("Resume not found.")
        if resume.status != ParseStatus.PARSED or resume.parsed_data is None:
            raise ConflictError("The resume has not been analyzed by the AI yet. Wait until its status is 'parsed'.")
        if payload.job_description_id is not None:
            job = await self._session.scalar(
                select(JobDescription).where(
                    JobDescription.id == payload.job_description_id, JobDescription.user_id == user_id
                )
            )
            if job is None:
                raise NotFoundError("Job description not found.")
            if job.status != ParseStatus.PARSED or job.parsed_data is None:
                raise ConflictError("The job description has not been analyzed yet. Wait until its status is 'parsed'.")

        interview = InterviewSession(
            user_id=user_id,
            resume_id=resume.id,
            job_description_id=payload.job_description_id,
            status=GENERATING,
            requested_count=payload.question_count,
            skill_gaps=[],
            warnings=[],
        )
        self._session.add(interview)
        await self._session.commit()
        logger.info("Interview %s created (%d questions requested)", interview.id, payload.question_count)
        return await self.get(user_id, interview.id)

    async def retry(self, user_id: uuid.UUID, interview_id: uuid.UUID) -> InterviewSession:
        interview = await self.get(user_id, interview_id)
        if interview.status == READY:
            raise ConflictError("This interview already has its questions. Start a new interview for new questions.")
        if _is_actively_generating(interview):
            raise ConflictError("Questions are still being generated.")
        await self._session.execute(delete(InterviewQuestion).where(InterviewQuestion.session_id == interview.id))
        interview.status = GENERATING
        interview.error_message = None
        interview.warnings = []
        interview.updated_at = utc_now()
        await self._session.commit()
        return await self.get(user_id, interview.id)

    async def list_interviews(self, user_id: uuid.UUID, resume_id: uuid.UUID | None = None) -> list[InterviewSession]:
        query = select(InterviewSession).options(*_WITH_ALL).where(InterviewSession.user_id == user_id)
        if resume_id is not None:
            query = query.where(InterviewSession.resume_id == resume_id)
        return list((await self._session.scalars(query.order_by(InterviewSession.created_at.desc()))).all())

    async def get(self, user_id: uuid.UUID, interview_id: uuid.UUID) -> InterviewSession:
        interview = await self._session.scalar(
            select(InterviewSession)
            .options(*_WITH_ALL)
            .where(InterviewSession.id == interview_id, InterviewSession.user_id == user_id)
            .execution_options(populate_existing=True)
        )
        if interview is None:
            raise NotFoundError("Interview not found.")
        if interview.status == GENERATING and not _is_actively_generating(interview):
            interview.status = FAILED
            interview.error_message = INTERRUPTED
            await self._session.commit()
        return interview

    async def delete(self, user_id: uuid.UUID, interview_id: uuid.UUID) -> None:
        interview = await self.get(user_id, interview_id)
        await self._session.delete(interview)
        await self._session.commit()

    async def answer(
        self, user_id: uuid.UUID, interview_id: uuid.UUID, question_id: uuid.UUID, answer: str
    ) -> InterviewSession:
        interview = await self.get(user_id, interview_id)
        question = next((q for q in interview.questions if q.id == question_id), None)
        if question is None:
            raise NotFoundError("Question not found in this interview.")

        started = time.perf_counter()
        evaluator = AnswerEvaluator(self._llm, num_ctx=self._settings.ollama_num_ctx)
        evaluation = await evaluator.evaluate(question.question, question.criteria, answer, interview.resume.extracted_text)
        question.answer = answer
        question.evaluation = evaluation.model_dump(mode="json")
        question.answered_at = utc_now()
        interview.updated_at = utc_now()
        await self._session.commit()
        logger.info(
            "Interview %s: answer evaluated, score=%d (%.1fs)", interview.id, evaluation.score, time.perf_counter() - started
        )
        return await self.get(user_id, interview.id)


async def _skill_gaps(
    session: AsyncSession, llm: OllamaClient, settings: Settings, interview: InterviewSession
) -> tuple[list[str], str | None]:
    """Mandatory job skills missing from the resume, from the (reused or computed) match."""
    if interview.job_description_id is None:
        return [], None
    try:
        outcome = await AgentTools(session, llm, settings).get_or_compute_match(
            interview.user_id, interview.resume_id, interview.job_description_id
        )
    except (AppError, LLMError) as exc:
        logger.warning("Interview %s: skill gaps unavailable (%s)", interview.id, type(exc).__name__)
        return [], "The job's skill gaps could not be computed, so they are not included."
    return outcome.missing_mandatory_skills, None


async def run_interview_generation(
    interview_id: uuid.UUID,
    session_factory: async_sessionmaker[AsyncSession],
    llm: OllamaClient,
    settings: Settings,
) -> None:
    """Generate and store the questions of an interview. Runs after the response is sent; never raises."""
    async with session_factory() as session:
        interview = await session.scalar(
            select(InterviewSession)
            .options(joinedload(InterviewSession.resume), joinedload(InterviewSession.job_description))
            .where(InterviewSession.id == interview_id)
        )
        if interview is None or interview.status != GENERATING:
            return
        started = time.perf_counter()
        try:
            resume = ResumeData.model_validate(interview.resume.parsed_data)
            job_document = interview.job_description
            job = JobDescriptionData.model_validate(job_document.parsed_data) if job_document else None
            skill_gaps, gap_warning = await _skill_gaps(session, llm, settings, interview)

            generator = QuestionGenerator(llm, num_ctx=settings.ollama_num_ctx)
            result = await generator.generate(
                interview.requested_count, resume, interview.resume.extracted_text, job, skill_gaps
            )
            warnings = [gap_warning] if gap_warning else []
            if result.failed_categories:
                warnings.append("Some question types could not be generated: " + ", ".join(result.failed_categories) + ".")
            if result.dropped_questions:
                warnings.append(f"{result.dropped_questions} AI question(s) were removed because they could not be verified against your resume.")
            if result.removed_answers:
                warnings.append(f"{result.removed_answers} model answer(s) were removed because they contained facts not in your resume.")

            interview.skill_gaps = skill_gaps
            interview.warnings = warnings
            interview.model = llm.model
            if not result.questions:
                interview.status = FAILED
                interview.error_message = NO_USABLE_QUESTIONS
            else:
                for position, item in enumerate(result.questions, start=1):
                    session.add(
                        InterviewQuestion(
                            session_id=interview.id,
                            position=position,
                            category=item.category,
                            question=item.question,
                            focus=item.focus,
                            resume_evidence=item.resume_evidence,
                            suggested_answer=item.suggested_answer,
                            criteria=item.criteria,
                        )
                    )
                interview.status = READY
            interview.updated_at = utc_now()
            await session.commit()
            logger.info(
                "Interview %s: %d question(s) generated (%.1fs)",
                interview.id, len(result.questions), time.perf_counter() - started,
            )  # fmt: skip
        except LLMError as exc:
            await _mark_failed(session, interview_id, PARSE_FAILURE_MESSAGES.get(type(exc), "AI generation failed. Please retry."))
            logger.warning("Interview %s: question generation failed: %s", interview_id, type(exc).__name__)
        except Exception:
            logger.exception("Unexpected error while generating interview %s", interview_id)
            await _mark_failed(session, interview_id, "Unexpected error while generating questions. Please retry.")


async def _mark_failed(session: AsyncSession, interview_id: uuid.UUID, message: str) -> None:
    """Record a failure without leaving the interview stuck in 'generating' (it may have been deleted meanwhile)."""
    try:
        await session.rollback()
        interview = await session.get(InterviewSession, interview_id, populate_existing=True)
        if interview is not None:
            interview.status = FAILED
            interview.error_message = message
            interview.updated_at = utc_now()
            await session.commit()
    except Exception:
        logger.exception("Could not mark interview %s as failed", interview_id)
