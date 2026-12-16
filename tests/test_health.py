from fastapi.testclient import TestClient

from app import __version__
from app.core.config import Settings, get_settings
from app.main import app


def test_health_returns_ok(client: TestClient) -> None:
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["version"] == __version__


def test_health_uses_injected_settings(client: TestClient) -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(app_env="test", app_name="Test App")
    try:
        body = client.get("/api/v1/health").json()
    finally:
        app.dependency_overrides.clear()

    assert body["environment"] == "test"
    assert body["app_name"] == "Test App"


def test_unknown_route_returns_404(client: TestClient) -> None:
    assert client.get("/api/v1/does-not-exist").status_code == 404
