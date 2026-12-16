"""Database connectivity check used by the /health/db endpoint."""

import logging
import time
from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DatabaseHealth:
    reachable: bool
    server_version: str | None = None
    pgvector_available: bool = False  # extension can be enabled on this server
    pgvector_installed: bool = False  # extension is already enabled in this database
    latency_ms: float | None = None


async def check_database(engine: AsyncEngine) -> DatabaseHealth:
    """Run lightweight read-only queries. Never raises; failures are reported as unreachable."""
    started = time.perf_counter()
    try:
        async with engine.connect() as conn:
            version = (await conn.execute(text("SHOW server_version"))).scalar_one()
            vector_row = (
                await conn.execute(
                    text("SELECT installed_version FROM pg_available_extensions WHERE name = 'vector'")
                )
            ).first()
    except (SQLAlchemyError, OSError, TimeoutError) as exc:
        # OSError covers DNS/network/SSL failures; TimeoutError covers a slow Neon wake-up.
        logger.warning("Database health check failed: %s: %s", type(exc).__name__, exc)
        return DatabaseHealth(reachable=False)

    return DatabaseHealth(
        reachable=True,
        server_version=version,
        pgvector_available=vector_row is not None,
        pgvector_installed=vector_row is not None and vector_row.installed_version is not None,
        latency_ms=round((time.perf_counter() - started) * 1000, 1),
    )
