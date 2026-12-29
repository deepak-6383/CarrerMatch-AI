"""Helpers to test the MCP server with the real MCP SDK client over HTTP, in-process.

The client speaks the actual MCP protocol over Streamable HTTP; httpx2's ASGI transport
delivers the requests to our app directly, without opening a network port.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from starlette.applications import Starlette

from app.core.config import Settings
from app.mcp_server.server import create_mcp_app
from app.mcp_server.tools import ToolDeps

BASE_URL = "http://127.0.0.1:8000"  # an allowed Host for the DNS-rebinding protection
FULL_TOKEN = "full-access-test-token-0123456789abcdef"
READONLY_TOKEN = "read-only-test-token-0123456789abcdef"


def mcp_settings(**overrides: Any) -> Settings:
    values = {"mcp_api_token": FULL_TOKEN, "mcp_readonly_token": READONLY_TOKEN, **overrides}
    return Settings(**values)


@asynccontextmanager
async def running_mcp_app(deps: ToolDeps) -> AsyncIterator[Starlette]:
    app = create_mcp_app(deps)
    async with app.router.lifespan_context(app):
        yield app


def http_client(app: Starlette, token: str | None, **headers: str) -> httpx2.AsyncClient:
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    return httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url=BASE_URL, headers=headers)


@asynccontextmanager
async def mcp_client(app: Starlette, token: str) -> AsyncIterator[Client]:
    async with http_client(app, token) as http:
        async with Client(streamable_http_client(f"{BASE_URL}/mcp", http_client=http)) as client:
            yield client


def error_text(result: Any) -> str:
    assert result.is_error, f"expected a tool error, got {result.structured_content}"
    return " ".join(c.text for c in result.content)
