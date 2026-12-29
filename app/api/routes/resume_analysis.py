"""AI Resume Analyzer endpoints (SOW Module 2)."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import CurrentUserDep, get_resume_analysis_service
from app.schemas.resume_analysis import ResumeAnalysisOut
from app.services.resume_analysis.service import ResumeAnalysisService

router = APIRouter(prefix="/resumes", tags=["Resume Analyzer"])

ServiceDep = Annotated[ResumeAnalysisService, Depends(get_resume_analysis_service)]


@router.post(
    "/{resume_id}/analysis",
    response_model=ResumeAnalysisOut,
    summary="Analyze resume quality",
    description=(
        "Runs the rule-based quality checks and asks the AI for improvement suggestions "
        "(can take up to a minute). Replaces any earlier analysis of this resume. "
        "If the AI model is unavailable, the rule-based report is still returned, with a warning."
    ),
)
async def analyze_resume(resume_id: uuid.UUID, user: CurrentUserDep, service: ServiceDep) -> ResumeAnalysisOut:
    return ResumeAnalysisOut.model_validate(await service.analyze(user.id, resume_id))


@router.get("/{resume_id}/analysis", response_model=ResumeAnalysisOut, summary="Get the latest resume analysis")
async def get_resume_analysis(resume_id: uuid.UUID, user: CurrentUserDep, service: ServiceDep) -> ResumeAnalysisOut:
    return ResumeAnalysisOut.model_validate(await service.get(user.id, resume_id))
