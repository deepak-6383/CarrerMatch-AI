"""Async engine and session factory creation.

Shared by the FastAPI app (lifespan) and Alembic (migrations/env.py), so both
connect to the database in exactly the same way.
"""

from typing import Any

from sqlalchemy.engine import URL, make_url
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import Settings

# Query parameters understood by libpq (psql, psycopg) but rejected by asyncpg.
# Neon's copy-paste connection strings include them.
_LIBPQ_ONLY_PARAMS = ("sslmode", "channel_binding")
_POSTGRES_SCHEMES = {"postgres", "postgresql"}


def to_asyncpg_url(raw_url: str) -> tuple[URL, dict[str, Any]]:
    """Convert a standard PostgreSQL URL (e.g. copied from Neon) into an asyncpg URL.

    Returns the URL plus asyncpg connect arguments derived from removed params:
    `sslmode=require` becomes `ssl="require"`, which asyncpg understands natively.
    """
    url = make_url(raw_url)
    if url.get_backend_name() not in _POSTGRES_SCHEMES:
        raise ValueError("DATABASE_URL must be a PostgreSQL URL (postgresql://...)")

    connect_args: dict[str, Any] = {}
    sslmode = url.query.get("sslmode")
    if isinstance(sslmode, str):
        connect_args["ssl"] = sslmode

    url = url.set(drivername="postgresql+asyncpg").difference_update_query(_LIBPQ_ONLY_PARAMS)
    return url, connect_args


def create_engine(settings: Settings) -> AsyncEngine:
    """Create the application's pooled async engine. Does not open a connection yet."""
    if settings.database_url is None:
        raise ValueError("DATABASE_URL is not configured")

    url, connect_args = to_asyncpg_url(settings.database_url.get_secret_value())
    connect_args["timeout"] = settings.db_connect_timeout_seconds

    return create_async_engine(
        url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_recycle=settings.db_pool_recycle_seconds,
        pool_pre_ping=True,  # transparently replace connections Neon closed while idle
        echo=settings.db_echo_sql,
        connect_args=connect_args,
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    # expire_on_commit=False: objects stay readable after commit (needed in async code,
    # where lazy-reloading attributes would require another awaited query).
    return async_sessionmaker(engine, expire_on_commit=False)
