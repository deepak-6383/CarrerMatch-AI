"""Job Description Analyzer endpoints (SOW Module 3)."""

import uuid
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.dependencies import (
    CurrentUserDep,
    get_job_description_parser,
    get_job_description_service,
    get_session_factory,
)
from app.schemas.job_description import (
    JobDescriptionCreate,
    JobDescriptionData,
    JobDescriptionDetail,
    JobDescriptionSummary,
)
from app.services.job_description.parser import JobDescriptionParser
from app.services.job_description.service import JobDescriptionService, run_job_description_parsing

router = APIRouter(prefix="/job-descriptions", tags=["Job Descriptions"])

ServiceDep = Annotated[JobDescriptionService, Depends(get_job_description_service)]
ParserDep = Annotated[JobDescriptionParser, Depends(get_job_description_parser)]
SessionFactoryDep = Annotated[async_sessionmaker[AsyncSession], Depends(get_session_factory)]


@router.post(
    "",
    response_model=JobDescriptionDetail,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Add a job description for analysis",
    description=(
        "Stores the pasted text immediately. AI analysis then runs in the background: "
        "poll `GET /job-descriptions/{id}` until `status` is `parsed` or `failed`."
    ),
)
async def create_job_description(
    payload: JobDescriptionCreate,
    user: CurrentUserDep,
    service: ServiceDep,
    parser: ParserDep,
    session_factory: SessionFactoryDep,
    background_tasks: BackgroundTasks,
) -> JobDescriptionDetail:
    job = await service.create(user.id, payload)
    background_tasks.add_task(run_job_description_parsing, job.id, session_factory, parser)
    return JobDescriptionDetail.model_validate(job)


@router.get("", response_model=list[JobDescriptionSummary], summary="List my job descriptions")
async def list_job_descriptions(user: CurrentUserDep, service: ServiceDep) -> list[JobDescriptionSummary]:
    return [JobDescriptionSummary.model_validate(j) for j in await service.list_job_descriptions(user.id)]


@router.get(
    "/{job_id}", response_model=JobDescriptionDetail, summary="Get a job description with its extracted requirements"
)
async def get_job_description(job_id: uuid.UUID, user: CurrentUserDep, service: ServiceDep) -> JobDescriptionDetail:
    return JobDescriptionDetail.model_validate(await service.get_job_description(user.id, job_id))


@router.put(
    "/{job_id}/parsed-data",
    response_model=JobDescriptionDetail,
    summary="Review and correct the extracted requirements",
    description="Replaces the structured data with the user's reviewed version.",
)
async def update_parsed_data(
    job_id: uuid.UUID, payload: JobDescriptionData, user: CurrentUserDep, service: ServiceDep
) -> JobDescriptionDetail:
    return JobDescriptionDetail.model_validate(await service.update_parsed_data(user.id, job_id, payload))


@router.post(
    "/{job_id}/parse",
    response_model=JobDescriptionDetail,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Re-run AI analysis",
    description="Use after a failed analysis. Overwrites previous AI results and manual corrections.",
)
async def reparse_job_description(
    job_id: uuid.UUID,
    user: CurrentUserDep,
    service: ServiceDep,
    parser: ParserDep,
    session_factory: SessionFactoryDep,
    background_tasks: BackgroundTasks,
) -> JobDescriptionDetail:
    job = await service.request_parsing(user.id, job_id)
    background_tasks.add_task(run_job_description_parsing, job.id, session_factory, parser)
    return JobDescriptionDetail.model_validate(job)


@router.delete("/{job_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete a job description")
async def delete_job_description(job_id: uuid.UUID, user: CurrentUserDep, service: ServiceDep) -> None:
    await service.delete_job_description(user.id, job_id)
