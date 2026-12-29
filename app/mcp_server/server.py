"""Builds the CareerMatch MCP server and its Streamable HTTP app.

Transport: Streamable HTTP at /mcp on the same server as the REST API, in stateless JSON mode:
every request is independent (no server-side session to keep or lose on restart), which is
all a tools-only server needs.

The app is built inside the FastAPI lifespan, not at import time, because the SDK's session
manager can only be started once per instance (tests start the lifespan many times).
"""

import logging

from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.types import Receive, Scope, Send

from app import __version__
from app.mcp_server.auth import READ_SCOPE, StaticTokenVerifier
from app.mcp_server.tools import ToolDeps, register_tools

logger = logging.getLogger(__name__)

MCP_PATH = "/mcp"

INSTRUCTIONS = (
    "CareerMatch AI job management. Use list_documents to find resume and job description ids, "
    "get_match_score to see how well a resume fits a job, and the *_application tools to track "
    "job applications. Always ask the user before calling delete_application with confirm=true."
)


def create_mcp_server(deps: ToolDeps) -> MCPServer:
    settings = deps.settings
    server = MCPServer(
        name="careermatch-ai",
        title="CareerMatch AI",
        version=__version__,
        instructions=INSTRUCTIONS,
        token_verifier=StaticTokenVerifier(settings),
        auth=AuthSettings(
            issuer_url=settings.mcp_public_url,  # tokens are issued by this server's own configuration
            resource_server_url=None,
            required_scopes=[READ_SCOPE],  # every request needs at least read access
        ),
        log_level=settings.log_level,
    )
    register_tools(server, deps)
    return server


def create_mcp_app(deps: ToolDeps) -> Starlette:
    """The ASGI app serving MCP at /mcp (bearer auth, Host/Origin checks, stateless JSON)."""
    server = create_mcp_server(deps)
    return server.streamable_http_app(
        streamable_http_path=MCP_PATH,
        stateless_http=True,
        json_response=True,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=deps.settings.mcp_allowed_hosts,
            allowed_origins=deps.settings.mcp_allowed_origins,
        ),
    )


async def _send_json(send: Send, status: int, body: bytes) -> None:
    await send(
        {"type": "http.response.start", "status": status, "headers": [(b"content-type", b"application/json")]}
    )
    await send({"type": "http.response.body", "body": body})


class MCPEndpoint:
    """ASGI endpoint mounted at /mcp in FastAPI: forwards to the MCP app built in the lifespan."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        mcp_app = getattr(scope["app"].state, "mcp_app", None)
        if mcp_app is None:
            await _send_json(
                send, 503, b'{"detail": "The MCP server is not enabled. Set MCP_API_TOKEN and DATABASE_URL."}'
            )
            return
        await mcp_app(scope, receive, send)
