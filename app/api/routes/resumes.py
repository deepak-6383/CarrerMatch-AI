"""Resume Management endpoints (SOW Module 1)."""

import uuid
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, File, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.dependencies import (
    CurrentUserDep,
    get_resume_parser,
    get_resume_service,
    get_session_factory,
)
from app.core.exceptions import PayloadTooLargeError
from app.schemas.resume import ResumeData, ResumeDetail, ResumeSummary
from app.services.resume.parser import ResumeParser
from app.services.resume.service import ResumeService, run_resume_parsing

router = APIRouter(prefix="/resumes", tags=["Resumes"])

ServiceDep = Annotated[ResumeService, Depends(get_resume_service)]
ParserDep = Annotated[ResumeParser, Depends(get_resume_parser)]
SessionFactoryDep = Annotated[async_sessionmaker[AsyncSession], Depends(get_session_factory)]


@router.post(
    "",
    response_model=ResumeDetail,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a PDF resume",
    description=(
        "Validates the PDF and extracts its text immediately. AI parsing then runs in the "
        "background: poll `GET /resumes/{id}` until `status` is `parsed` or `failed`."
    ),
)
async def upload_resume(
    file: Annotated[UploadFile, File(description="Text-based PDF resume")],
    user: CurrentUserDep,
    service: ServiceDep,
    parser: ParserDep,
    session_factory: SessionFactoryDep,
    background_tasks: BackgroundTasks,
) -> ResumeDetail:
    # Read at most limit + 1 bytes: enough to detect an oversized file without loading all of it.
    data = await file.read(service.max_upload_bytes + 1)
    if len(data) > service.max_upload_bytes:
        raise PayloadTooLargeError("The file exceeds the maximum allowed size.")

    resume = await service.create_from_upload(user.id, file.filename, file.content_type, data)
    background_tasks.add_task(run_resume_parsing, resume.id, session_factory, parser)
    return ResumeDetail.model_validate(resume)


@router.get("", response_model=list[ResumeSummary], summary="List my resumes")
async def list_resumes(user: CurrentUserDep, service: ServiceDep) -> list[ResumeSummary]:
    return [ResumeSummary.model_validate(r) for r in await service.list_resumes(user.id)]


@router.get("/{resume_id}", response_model=ResumeDetail, summary="Get a resume with its extracted data")
async def get_resume(resume_id: uuid.UUID, user: CurrentUserDep, service: ServiceDep) -> ResumeDetail:
    return ResumeDetail.model_validate(await service.get_resume(user.id, resume_id))


@router.put(
    "/{resume_id}/parsed-data",
    response_model=ResumeDetail,
    summary="Correct the extracted resume information",
    description="Replaces the structured data with the user's corrected version.",
)
async def update_parsed_data(
    resume_id: uuid.UUID, payload: ResumeData, user: CurrentUserDep, service: ServiceDep
) -> ResumeDetail:
    return ResumeDetail.model_validate(await service.update_parsed_data(user.id, resume_id, payload))


@router.post(
    "/{resume_id}/parse",
    response_model=ResumeDetail,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Re-run AI parsing",
    description="Use after a failed parse. Overwrites previous AI results and manual corrections.",
)
async def reparse_resume(
    resume_id: uuid.UUID,
    user: CurrentUserDep,
    service: ServiceDep,
    parser: ParserDep,
    session_factory: SessionFactoryDep,
    background_tasks: BackgroundTasks,
) -> ResumeDetail:
    resume = await service.request_parsing(user.id, resume_id)
    background_tasks.add_task(run_resume_parsing, resume.id, session_factory, parser)
    return ResumeDetail.model_validate(resume)


@router.delete("/{resume_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete a resume")
async def delete_resume(resume_id: uuid.UUID, user: CurrentUserDep, service: ServiceDep) -> None:
    await service.delete_resume(user.id, resume_id)
