"""CORS is off by default and only allows the configured frontend origin when enabled."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import create_app

ORIGIN = "https://careermatch.example.app"


@pytest.fixture
def fresh_settings() -> Iterator[None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def preflight(client: TestClient, origin: str):  # type: ignore[no-untyped-def]
    return client.options(
        "/api/v1/health", headers={"Origin": origin, "Access-Control-Request-Method": "GET"}
    )


def test_cors_disabled_by_default(monkeypatch: pytest.MonkeyPatch, fresh_settings: None) -> None:
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "[]")
    response = TestClient(create_app()).get("/api/v1/health", headers={"Origin": ORIGIN})
    assert "access-control-allow-origin" not in response.headers


def test_cors_allows_only_configured_origin(monkeypatch: pytest.MonkeyPatch, fresh_settings: None) -> None:
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", f'["{ORIGIN}"]')
    client = TestClient(create_app())
    allowed = preflight(client, ORIGIN)
    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == ORIGIN
    denied = preflight(client, "https://evil.example.com")
    assert "access-control-allow-origin" not in denied.headers


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", []),
        ("[]", []),
        ('["https://a.vercel.app"]', ["https://a.vercel.app"]),
        ("https://a.vercel.app/", ["https://a.vercel.app"]),
        ("https://a.vercel.app, https://b.app", ["https://a.vercel.app", "https://b.app"]),
    ],
)
def test_cors_origins_accept_common_formats(monkeypatch: pytest.MonkeyPatch, raw: str, expected: list[str]) -> None:
    from app.core.config import Settings

    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", raw)
    assert Settings(_env_file=None).cors_allowed_origins == expected
