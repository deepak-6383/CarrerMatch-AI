"""Resume-to-Job Matching endpoints (SOW Module 4)."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, status

from app.api.dependencies import CurrentUserDep, get_match_service
from app.schemas.match import MatchCreate, MatchDetail, MatchSummary
from app.services.matching.service import MatchService

router = APIRouter(prefix="/matches", tags=["Matches"])

ServiceDep = Annotated[MatchService, Depends(get_match_service)]


@router.post(
    "",
    response_model=MatchDetail,
    status_code=status.HTTP_200_OK,
    summary="Match a resume against a job description",
    description=(
        "Both documents must be analyzed (`status: parsed`). Computes an explainable score from "
        "skills (40), relevant experience (25), responsibility fit via semantic similarity (20) and "
        "requirement alignment (15). Matching the same pair again recomputes and replaces the result."
    ),
)
async def create_match(payload: MatchCreate, user: CurrentUserDep, service: ServiceDep) -> MatchDetail:
    match = await service.create_or_update(user.id, payload.resume_id, payload.job_description_id)
    return MatchDetail.model_validate(match)


@router.get("", response_model=list[MatchSummary], summary="List my matches (best first)")
async def list_matches(
    user: CurrentUserDep,
    service: ServiceDep,
    resume_id: Annotated[uuid.UUID | None, Query(description="Only matches for this resume")] = None,
    job_description_id: Annotated[uuid.UUID | None, Query(description="Only matches for this job")] = None,
) -> list[MatchSummary]:
    matches = await service.list_matches(user.id, resume_id, job_description_id)
    return [MatchSummary.model_validate(m) for m in matches]


@router.get("/{match_id}", response_model=MatchDetail, summary="Get a match with its full explanation")
async def get_match(match_id: uuid.UUID, user: CurrentUserDep, service: ServiceDep) -> MatchDetail:
    return MatchDetail.model_validate(await service.get_match(user.id, match_id))


@router.delete("/{match_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete a match")
async def delete_match(match_id: uuid.UUID, user: CurrentUserDep, service: ServiceDep) -> None:
    await service.delete_match(user.id, match_id)
