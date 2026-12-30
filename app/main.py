"""FastAPI application entry point.

Run locally with:  python -m uvicorn app.main:app --reload
"""

import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.error_handlers import register_exception_handlers
from app.api.router import api_router
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.session import create_engine, create_session_factory
from app.mcp_server.server import MCP_PATH, MCPEndpoint, create_mcp_app
from app.mcp_server.tools import ToolDeps
from app.services.llm.factory import create_llm_client

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup/shutdown hook: create shared clients once, close them on shutdown."""
    settings = get_settings()
    logger.info("Starting %s v%s (env=%s)", settings.app_name, __version__, settings.app_env)

    # Attribute name kept for compatibility; it holds the client of the configured provider.
    app.state.ollama_client = create_llm_client(settings)
    logger.info(
        "LLM client ready (provider=%s, model=%s, embedding_model=%s)",
        app.state.ollama_client.provider,
        app.state.ollama_client.model,
        app.state.ollama_client.embedding_model,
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

    app.state.mcp_app = None
    try:
        # The exit stack stops the MCP server (if started) before the clients below are closed.
        async with AsyncExitStack() as stack:
            if settings.mcp_api_token is None or app.state.db_session_factory is None:
                logger.info("MCP server disabled (requires MCP_API_TOKEN and DATABASE_URL)")
            else:
                deps = ToolDeps(settings, app.state.db_session_factory, app.state.ollama_client)
                mcp_app = create_mcp_app(deps)
                # Mounted apps do not get lifespan events: start the MCP session manager here.
                await stack.enter_async_context(mcp_app.router.lifespan_context(mcp_app))
                app.state.mcp_app = mcp_app
                logger.info(
                    "MCP server ready at %s (read-only token %s)",
                    MCP_PATH,
                    "configured" if settings.mcp_readonly_token else "not configured",
                )
            yield
    finally:
        app.state.mcp_app = None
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
    if settings.cors_allowed_origins:
        # Only needed when the frontend is served from another origin (e.g. Vercel -> Render).
        # No cookies are used, so credentials stay disabled.
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_allowed_origins,
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
            allow_headers=["Content-Type", "Accept"],
            max_age=600,
        )
    app.include_router(api_router, prefix=settings.api_v1_prefix)
    # MCP endpoint for AI clients (outside the versioned REST prefix, not part of the OpenAPI docs).
    app.add_route(MCP_PATH, MCPEndpoint(), include_in_schema=False)
    return app


app = create_app()
