"""Job Application Tracker endpoints (SOW Module 8)."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, status

from app.api.dependencies import CurrentUserDep, get_application_service
from app.db.models.job_application import ApplicationStatus
from app.schemas.application import (
    ApplicationCreate,
    ApplicationDetail,
    ApplicationOut,
    ApplicationUpdate,
    StatusChange,
)
from app.services.application.service import ApplicationService

router = APIRouter(prefix="/applications", tags=["Job Applications"])

ServiceDep = Annotated[ApplicationService, Depends(get_application_service)]


@router.post(
    "",
    response_model=ApplicationDetail,
    status_code=status.HTTP_201_CREATED,
    summary="Track a new job application",
    description=(
        "Link an analyzed job description (`job_description_id`) to copy its company and title, "
        "or give `company_name` and `job_title` for a job that is not in CareerMatch."
    ),
)
async def create_application(payload: ApplicationCreate, user: CurrentUserDep, service: ServiceDep) -> ApplicationDetail:
    return ApplicationDetail.model_validate(await service.create(user.id, payload))


@router.get("", response_model=list[ApplicationOut], summary="List my applications (most recently updated first)")
async def list_applications(
    user: CurrentUserDep,
    service: ServiceDep,
    status_filter: Annotated[ApplicationStatus | None, Query(alias="status")] = None,
) -> list[ApplicationOut]:
    return [ApplicationOut.model_validate(a) for a in await service.list_applications(user.id, status_filter)]


@router.get("/{application_id}", response_model=ApplicationDetail, summary="Get an application with its history")
async def get_application(application_id: uuid.UUID, user: CurrentUserDep, service: ServiceDep) -> ApplicationDetail:
    return ApplicationDetail.model_validate(await service.get_application(user.id, application_id))


@router.patch(
    "/{application_id}",
    response_model=ApplicationDetail,
    summary="Update application details",
    description="Only the fields sent are changed. Use `POST /applications/{id}/status` to change the status.",
)
async def update_application(
    application_id: uuid.UUID, payload: ApplicationUpdate, user: CurrentUserDep, service: ServiceDep
) -> ApplicationDetail:
    return ApplicationDetail.model_validate(await service.update(user.id, application_id, payload))


@router.post(
    "/{application_id}/status",
    response_model=ApplicationDetail,
    summary="Move the application to a new status",
    description="Only allowed transitions are accepted (see `allowed_next_statuses`); each change is recorded.",
)
async def change_status(
    application_id: uuid.UUID, payload: StatusChange, user: CurrentUserDep, service: ServiceDep
) -> ApplicationDetail:
    return ApplicationDetail.model_validate(
        await service.change_status(user.id, application_id, payload.status, payload.note)
    )


@router.delete("/{application_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete an application")
async def delete_application(application_id: uuid.UUID, user: CurrentUserDep, service: ServiceDep) -> None:
    await service.delete(user.id, application_id)
