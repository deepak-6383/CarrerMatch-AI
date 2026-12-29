"""Main dashboard and analytics endpoint (SOW Module 10)."""

from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import CurrentUserDep, get_dashboard_service
from app.schemas.dashboard import DashboardData
from app.services.dashboard import DashboardService

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])


@router.get(
    "",
    response_model=DashboardData,
    summary="Dashboard statistics",
    description=(
        "Resume overview, analyzed jobs, match scores, application pipeline, skill gaps of the latest "
        "resume, interview practice and recent activity. Computed from stored data (no AI)."
    ),
)
async def get_dashboard(
    user: CurrentUserDep, service: Annotated[DashboardService, Depends(get_dashboard_service)]
) -> DashboardData:
    return await service.get(user.id)
