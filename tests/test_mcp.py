"""Unit tests for the MCP server: authorization, tool definitions and input validation.

These run without a database: every request here is refused before a tool touches data.
"""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.config import Settings, get_settings
from app.mcp_server.auth import READ_SCOPE, WRITE_SCOPE, StaticTokenVerifier
from app.mcp_server.tools import ToolDeps
from app.main import app as fastapi_app
from tests.mcp_helpers import (
    FULL_TOKEN,
    READONLY_TOKEN,
    error_text,
    http_client,
    mcp_client,
    mcp_settings,
    running_mcp_app,
)

TOOLS_LIST = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
ACCEPT = {"Accept": "application/json, text/event-stream"}


def _deps(settings: Settings | None = None) -> ToolDeps:
    # No database / LLM: these tests never get past authorization or validation.
    return ToolDeps(settings or mcp_settings(), None, None)  # type: ignore[arg-type]


# ---------- token verification ----------


async def test_full_token_has_read_and_write_scopes() -> None:
    token = await StaticTokenVerifier(mcp_settings()).verify_token(FULL_TOKEN)
    assert token is not None
    assert set(token.scopes) == {READ_SCOPE, WRITE_SCOPE}
    assert token.subject == mcp_settings().default_user_email


async def test_readonly_token_has_only_read_scope() -> None:
    token = await StaticTokenVerifier(mcp_settings()).verify_token(READONLY_TOKEN)
    assert token is not None and token.scopes == [READ_SCOPE]


@pytest.mark.parametrize("presented", ["", "wrong", FULL_TOKEN[:-1], FULL_TOKEN + "x", FULL_TOKEN.upper()])
async def test_invalid_tokens_are_rejected(presented: str) -> None:
    assert await StaticTokenVerifier(mcp_settings()).verify_token(presented) is None


async def test_no_configured_tokens_rejects_everything() -> None:
    verifier = StaticTokenVerifier(Settings(mcp_api_token=None, mcp_readonly_token=None))
    assert await verifier.verify_token(FULL_TOKEN) is None


def test_short_tokens_are_refused_in_settings() -> None:
    with pytest.raises(ValidationError, match="at least 32"):
        Settings(mcp_api_token="too-short")


def test_identical_tokens_are_refused_in_settings() -> None:
    with pytest.raises(ValidationError, match="must differ"):
        Settings(mcp_api_token=FULL_TOKEN, mcp_readonly_token=FULL_TOKEN)


# ---------- HTTP-level authorization ----------


async def test_request_without_token_gets_401() -> None:
    async with running_mcp_app(_deps()) as app, http_client(app, None) as http:
        response = await http.post("/mcp", json=TOOLS_LIST, headers=ACCEPT)
    assert response.status_code == 401
    assert response.headers["www-authenticate"].startswith("Bearer")


async def test_request_with_wrong_token_gets_401() -> None:
    async with running_mcp_app(_deps()) as app, http_client(app, "x" * 40) as http:
        response = await http.post("/mcp", json=TOOLS_LIST, headers=ACCEPT)
    assert response.status_code == 401


async def test_foreign_host_header_is_refused() -> None:
    """DNS-rebinding protection: a page on another site cannot reach the local MCP server."""
    async with running_mcp_app(_deps()) as app, http_client(app, FULL_TOKEN, Host="evil.example:8000") as http:
        response = await http.post("/mcp", json=TOOLS_LIST, headers=ACCEPT)
    assert response.status_code == 421


# ---------- tool definitions (real MCP client) ----------

EXPECTED_TOOLS = {
    "list_documents",
    "get_dashboard",
    "list_interviews",
    "get_interview",
    "get_match_score",
    "list_applications",
    "get_application",
    "create_application",
    "update_application_status",
    "update_application_details",
    "delete_application",
}


async def test_tools_are_listed_with_schemas_and_hints() -> None:
    async with running_mcp_app(_deps()) as app, mcp_client(app, READONLY_TOKEN) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}

    assert set(tools) == EXPECTED_TOOLS
    for tool in tools.values():
        assert tool.description, tool.name
        assert tool.output_schema is not None, f"{tool.name} must return structured results"
    for name in ("list_documents", "list_applications", "get_application", "get_dashboard", "list_interviews", "get_interview"):
        assert tools[name].annotations.read_only_hint is True
    assert tools["delete_application"].annotations.destructive_hint is True

    create = tools["create_application"].input_schema["properties"]
    assert create["notes"]["anyOf"][0]["maxLength"] == 5000
    assert "confirm" in tools["delete_application"].input_schema["properties"]


async def test_readonly_token_cannot_call_write_tools() -> None:
    async with running_mcp_app(_deps()) as app, mcp_client(app, READONLY_TOKEN) as client:
        for name, args in [
            ("create_application", {"company_name": "Acme", "job_title": "Engineer"}),
            ("update_application_status", {"application_id": "8e0c6a4e-2f1b-4a8e-9c1d-0b3f5e7a9c21", "status": "applied"}),
            ("delete_application", {"application_id": "8e0c6a4e-2f1b-4a8e-9c1d-0b3f5e7a9c21", "confirm": True}),
        ]:
            result = await client.call_tool(name, args)
            assert "Permission denied" in error_text(result), name


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ({"application_id": "not-a-uuid", "status": "applied"}, "valid UUID"),
        ({"application_id": "8e0c6a4e-2f1b-4a8e-9c1d-0b3f5e7a9c21", "status": "hired"}, "status"),
        ({"application_id": "8e0c6a4e-2f1b-4a8e-9c1d-0b3f5e7a9c21", "status": "applied", "note": "x" * 501}, "500"),
    ],
)
async def test_invalid_arguments_are_rejected_before_the_tool_runs(args: dict, expected: str) -> None:
    async with running_mcp_app(_deps()) as app, mcp_client(app, FULL_TOKEN) as client:
        result = await client.call_tool("update_application_status", args)
    assert expected in error_text(result)


# ---------- mounting in FastAPI ----------


def test_mcp_endpoint_returns_503_when_disabled() -> None:
    with TestClient(fastapi_app, base_url="http://127.0.0.1:8000") as client:
        fastapi_app.state.mcp_app = None  # as when MCP_API_TOKEN is not set
        response = client.post("/mcp", json=TOOLS_LIST, headers=ACCEPT)
    assert response.status_code == 503
    assert "MCP_API_TOKEN" in response.json()["detail"]


def test_fastapi_forwards_mcp_requests_with_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    if get_settings().database_url is None:
        pytest.skip("MCP is only enabled with a database configured")
    monkeypatch.setenv("MCP_API_TOKEN", FULL_TOKEN)
    monkeypatch.delenv("MCP_READONLY_TOKEN", raising=False)
    get_settings.cache_clear()
    try:
        with TestClient(fastapi_app, base_url="http://127.0.0.1:8000") as client:
            assert fastapi_app.state.mcp_app is not None
            response = client.post("/mcp", json=TOOLS_LIST, headers=ACCEPT)
    finally:
        get_settings.cache_clear()  # monkeypatch restores the environment after the test
    assert response.status_code == 401  # reached the MCP app, which requires a token


def test_blank_tokens_mean_mcp_is_disabled() -> None:
    settings = Settings(mcp_api_token="", mcp_readonly_token="   ")
    assert settings.mcp_api_token is None and settings.mcp_readonly_token is None
