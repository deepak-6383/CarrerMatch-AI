"""Response schemas for the health check endpoints."""

from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok"]
    app_name: str
    version: str
    environment: str


class DatabaseHealthResponse(BaseModel):
    status: Literal["ok", "unavailable", "not_configured"]
    server_version: str | None = None
    pgvector_available: bool = False
    pgvector_installed: bool = False
    latency_ms: float | None = None
