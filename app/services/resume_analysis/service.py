"""AI Resume Analyzer workflow: rule-based checks + verified AI suggestions, stored per resume."""

import logging
import time
import uuid
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload

from app.core.config import Settings
from app.core.exceptions import ConflictError, NotFoundError
from app.db.base import ParseStatus, utc_now
from app.db.models.resume import Resume
from app.db.models.resume_analysis import ResumeAnalysis
from app.schemas.resume import ResumeData
from app.schemas.resume_analysis import AIReview, ResumeAnalysisData
from app.services.llm.exceptions import LLMError
from app.services.llm.ollama_client import OllamaClient
from app.services.resume_analysis.checks import analyze_rules
from app.services.resume_analysis.reviewer import ResumeReviewer

logger = logging.getLogger(__name__)

AI_UNAVAILABLE = "AI suggestions are unavailable right now (the AI model could not be reached); the rule-based analysis below is complete. Try again later."


class ResumeAnalysisService:
    def __init__(self, session: AsyncSession, llm: OllamaClient, settings: Settings) -> None:
        self._session = session
        self._llm = llm
        self._settings = settings

    async def analyze(self, user_id: uuid.UUID, resume_id: uuid.UUID) -> ResumeAnalysis:
        resume = await self._session.scalar(select(Resume).where(Resume.id == resume_id, Resume.user_id == user_id))
        if resume is None:
            raise NotFoundError("Resume not found.")
        if resume.status != ParseStatus.PARSED or resume.parsed_data is None:
            raise ConflictError("The resume has not been analyzed by the AI yet. Wait until its status is 'parsed'.")
        data = ResumeData.model_validate(resume.parsed_data)

        started = time.perf_counter()
        findings = analyze_rules(data, datetime.now(UTC).date())
        warnings: list[str] = []
        ai_review: AIReview | None = None
        model: str | None = None
        try:
            reviewer = ResumeReviewer(self._llm, num_ctx=self._settings.ollama_num_ctx)
            ai_review, dropped = await reviewer.review(data, resume.extracted_text, findings.bullet_issues)
            model = self._llm.model
            if dropped:
                warnings.append(f"{dropped} AI suggestion(s) were removed because they were not supported by your resume.")
        except LLMError as exc:
            # The rule-based report is still useful on its own.
            logger.warning("Resume analysis %s: AI review unavailable (%s)", resume.id, type(exc).__name__)
            warnings.append(AI_UNAVAILABLE)

        result = ResumeAnalysisData(
            overall_score=findings.overall_score,
            rating=findings.rating,
            summary=findings.summary,
            components=findings.components,
            sections=findings.sections,
            missing_sections=findings.missing_sections,
            technical_skills=data.skills.technical,
            soft_skills=data.skills.soft,
            experience=findings.experience,
            bullet_issues=findings.bullet_issues,
            projects=findings.projects,
            recommendations=findings.recommendations,
            ai_review=ai_review,
            warnings=warnings,
        )

        analysis = await self._session.scalar(select(ResumeAnalysis).where(ResumeAnalysis.resume_id == resume.id))
        if analysis is None:
            analysis = ResumeAnalysis(user_id=user_id, resume_id=resume.id)
            self._session.add(analysis)
        analysis.overall_score = result.overall_score
        analysis.result = result.model_dump(mode="json")
        analysis.model = model
        analysis.updated_at = utc_now()  # re-checked now, even if the result is unchanged
        try:
            await self._session.commit()
        except IntegrityError as exc:  # analyzed twice at the same moment
            await self._session.rollback()
            raise ConflictError("This resume is already being analyzed. Try again in a moment.") from exc

        logger.info(
            "Resume %s analyzed: score=%d ai=%s (%.1fs)",
            resume.id, result.overall_score, ai_review is not None, time.perf_counter() - started,
        )  # fmt: skip
        return await self.get(user_id, resume.id)

    async def get(self, user_id: uuid.UUID, resume_id: uuid.UUID) -> ResumeAnalysis:
        analysis = await self._session.scalar(
            select(ResumeAnalysis)
            .options(joinedload(ResumeAnalysis.resume))
            .where(ResumeAnalysis.resume_id == resume_id, ResumeAnalysis.user_id == user_id)
            .execution_options(populate_existing=True)
        )
        if analysis is None:
            raise NotFoundError("This resume has not been analyzed yet.")
        return analysis
