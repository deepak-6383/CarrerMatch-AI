"""Authorization for the MCP server.

Every MCP request must carry `Authorization: Bearer <token>`. The SDK's bearer-auth middleware
calls `StaticTokenVerifier.verify_token`; an unknown token gets HTTP 401 before any tool runs.
Each token grants scopes, and every write tool checks for the write scope itself.

Version 1 of CareerMatch is single-user, so a token acts as the configured default user. With
real user accounts (Version 2) only this module changes: tokens would map to their own users.
"""

import hmac
import logging

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken
from mcp.server.mcpserver.exceptions import ToolError

from app.core.config import Settings

logger = logging.getLogger(__name__)

READ_SCOPE = "careermatch:read"
WRITE_SCOPE = "careermatch:write"


class StaticTokenVerifier:
    """Checks bearer tokens against the tokens configured in .env (implements the SDK's TokenVerifier)."""

    def __init__(self, settings: Settings) -> None:
        # (token, client id, scopes). Kept as bytes for the constant-time comparison.
        self._tokens: list[tuple[bytes, str, list[str]]] = []
        if settings.mcp_api_token is not None:
            self._tokens.append(
                (settings.mcp_api_token.get_secret_value().encode(), "full-access", [READ_SCOPE, WRITE_SCOPE])
            )
        if settings.mcp_readonly_token is not None:
            self._tokens.append((settings.mcp_readonly_token.get_secret_value().encode(), "read-only", [READ_SCOPE]))
        self._subject = settings.default_user_email

    async def verify_token(self, token: str) -> AccessToken | None:
        presented = token.encode()
        match = None
        # Compare against every token without stopping early, in constant time per comparison,
        # so response timing does not reveal how much of a token was right.
        for secret, client_id, scopes in self._tokens:
            if hmac.compare_digest(presented, secret):
                match = (client_id, scopes)
        if match is None:
            logger.warning("MCP request rejected: invalid bearer token")
            return None
        client_id, scopes = match
        return AccessToken(token=token, client_id=client_id, scopes=list(scopes), subject=self._subject)


def current_token() -> AccessToken:
    """The verified token of the MCP request being handled."""
    token = get_access_token()
    if token is None or token.subject is None:  # cannot happen behind the auth middleware
        raise ToolError("Not authenticated.")
    return token


def require_scope(scope: str) -> AccessToken:
    """Refuse the tool call unless the request's token has `scope`."""
    token = current_token()
    if scope not in token.scopes:
        logger.warning("MCP tool call refused: client %s lacks scope %s", token.client_id, scope)
        raise ToolError(f"Permission denied: this token does not have the '{scope}' scope.")
    return token
