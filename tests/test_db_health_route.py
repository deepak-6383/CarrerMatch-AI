"""API tests for GET /health/db. No real database: the engine and check are faked."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_db_engine
from app.api.routes import health as health_routes
from app.db.health import DatabaseHealth
from app.main import app


@pytest.fixture
def fake_engine(client: TestClient) -> Iterator[object]:
    engine = object()  # never used directly: check_database is monkeypatched
    app.dependency_overrides[get_db_engine] = lambda: engine
    yield engine
    app.dependency_overrides.clear()


def test_db_health_not_configured(client: TestClient) -> None:
    app.dependency_overrides[get_db_engine] = lambda: None
    try:
        response = client.get("/api/v1/health/db")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 503
    assert response.json()["status"] == "not_configured"


def test_db_health_ok(client: TestClient, fake_engine: object, monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_check(engine: object) -> DatabaseHealth:
        return DatabaseHealth(
            reachable=True, server_version="17.5", pgvector_available=True, pgvector_installed=False, latency_ms=12.3
        )

    monkeypatch.setattr(health_routes, "check_database", fake_check)
    response = client.get("/api/v1/health/db")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["server_version"] == "17.5"
    assert body["pgvector_available"] is True


def test_db_health_unreachable(client: TestClient, fake_engine: object, monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_check(engine: object) -> DatabaseHealth:
        return DatabaseHealth(reachable=False)

    monkeypatch.setattr(health_routes, "check_database", fake_check)
    response = client.get("/api/v1/health/db")

    assert response.status_code == 503
    assert response.json()["status"] == "unavailable"
