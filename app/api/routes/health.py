"""Health endpoints: API liveness and database connectivity."""

from typing import Annotated

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy.ext.asyncio import AsyncEngine

from app import __version__
from app.api.dependencies import get_db_engine
from app.core.config import Settings, get_settings
from app.db.health import check_database
from app.schemas.health import DatabaseHealthResponse, HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse, summary="API health check")
async def health_check(
    settings: Annotated[Settings, Depends(get_settings)],
) -> HealthResponse:
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=__version__,
        environment=settings.app_env,
    )


@router.get(
    "/health/db",
    response_model=DatabaseHealthResponse,
    summary="Database connectivity and pgvector availability",
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": DatabaseHealthResponse}},
)
async def database_health(
    response: Response,
    engine: Annotated[AsyncEngine | None, Depends(get_db_engine)],
) -> DatabaseHealthResponse:
    if engine is None:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return DatabaseHealthResponse(status="not_configured")

    health = await check_database(engine)
    if not health.reachable:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return DatabaseHealthResponse(status="unavailable")

    return DatabaseHealthResponse(
        status="ok",
        server_version=health.server_version,
        pgvector_available=health.pgvector_available,
        pgvector_installed=health.pgvector_installed,
        latency_ms=health.latency_ms,
    )
