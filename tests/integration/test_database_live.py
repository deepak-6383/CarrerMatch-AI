"""Live test against the real Neon database. Run with:  python -m pytest -m integration"""

from collections.abc import AsyncIterator

import pytest
from sqlalchemy.ext.asyncio import AsyncEngine

from app.core.config import get_settings
from app.db.health import check_database
from app.db.session import create_engine

pytestmark = pytest.mark.integration


@pytest.fixture
async def engine() -> AsyncIterator[AsyncEngine]:
    settings = get_settings()
    if settings.database_url is None:
        pytest.skip("DATABASE_URL is not set in backend/.env")
    db_engine = create_engine(settings)
    yield db_engine
    await db_engine.dispose()


async def test_database_is_reachable(engine: AsyncEngine) -> None:
    health = await check_database(engine)
    assert health.reachable, "Could not connect: check DATABASE_URL and that the Neon project is active"
    assert health.server_version


async def test_pgvector_is_available(engine: AsyncEngine) -> None:
    health = await check_database(engine)
    assert health.pgvector_available, "pgvector is required for the RAG module (Phase 5)"
