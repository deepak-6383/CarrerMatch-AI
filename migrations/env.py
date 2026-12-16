"""Alembic migration environment (async).

Based on Alembic's official `async` template, changed to:
- read DATABASE_URL from app settings (.env) instead of alembic.ini, so no secrets are committed;
- reuse the app's URL conversion, so migrations connect exactly like the app does;
- use the app's ORM metadata for `--autogenerate`.
"""

import asyncio
from logging.config import fileConfig
from typing import Any

from sqlalchemy import pool
from sqlalchemy.engine import URL, Connection
from sqlalchemy.ext.asyncio import create_async_engine

import app.db.models  # noqa: F401  (registers all models on Base.metadata)
from alembic import context
from app.core.config import get_settings
from app.db.base import Base
from app.db.session import to_asyncpg_url

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def get_database_url() -> tuple[URL, dict[str, Any]]:
    settings = get_settings()
    if settings.database_url is None:
        raise RuntimeError("DATABASE_URL is not set. Add it to backend/.env before running migrations.")
    url, connect_args = to_asyncpg_url(settings.database_url.get_secret_value())
    connect_args["timeout"] = settings.db_connect_timeout_seconds
    return url, connect_args


def run_migrations_offline() -> None:
    """Generate SQL scripts without connecting (alembic upgrade head --sql)."""
    url, _ = get_database_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata)

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    url, connect_args = get_database_url()
    # NullPool: a migration run is a short one-off process, so no connection pooling.
    connectable = create_async_engine(url, poolclass=pool.NullPool, connect_args=connect_args)

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


def run_migrations_online() -> None:
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
