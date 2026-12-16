"""FastAPI application entry point.

Run locally with:  python -m uvicorn app.main:app --reload
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import __version__
from app.api.error_handlers import register_exception_handlers
from app.api.router import api_router
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.session import create_engine, create_session_factory
from app.services.llm.ollama_client import OllamaClient

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup/shutdown hook: create shared clients once, close them on shutdown."""
    settings = get_settings()
    logger.info("Starting %s v%s (env=%s)", settings.app_name, __version__, settings.app_env)

    app.state.ollama_client = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        request_timeout=settings.ollama_request_timeout_seconds,
        connect_timeout=settings.ollama_connect_timeout_seconds,
        embedding_model=settings.ollama_embedding_model,
    )
    logger.info(
        "Ollama client ready (url=%s, model=%s, embedding_model=%s)",
        settings.ollama_base_url,
        settings.ollama_model,
        settings.ollama_embedding_model,
    )

    # The engine connects lazily on first use, so startup does not wait for Neon to wake up.
    app.state.db_engine = None
    app.state.db_session_factory = None
    if settings.database_url is not None:
        app.state.db_engine = create_engine(settings)
        app.state.db_session_factory = create_session_factory(app.state.db_engine)
        logger.info("Database engine ready (host=%s)", app.state.db_engine.url.host)
    else:
        logger.warning("DATABASE_URL is not set: database features are disabled")

    try:
        yield
    finally:
        await app.state.ollama_client.aclose()
        if app.state.db_engine is not None:
            await app.state.db_engine.dispose()
        logger.info("Shutting down %s", settings.app_name)


def create_app() -> FastAPI:
    """Application factory: builds a fully configured FastAPI instance."""
    settings = get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description="AI-powered resume analysis, job matching and career assistant.",
        lifespan=lifespan,
    )
    register_exception_handlers(app)
    app.include_router(api_router, prefix=settings.api_v1_prefix)
    return app


app = create_app()
