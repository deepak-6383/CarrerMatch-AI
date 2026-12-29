"""Unit tests for the database-unavailable exception handler."""

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from app.api.error_handlers import register_exception_handlers


def _app() -> FastAPI:
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/boom")
    async def boom() -> None:
        raise OperationalError("SELECT 1", {}, ConnectionError("secret-host:5432 closed"))

    return app


def test_db_connection_error_returns_json_503_without_details() -> None:
    response = TestClient(_app()).get("/boom")
    assert response.status_code == 503
    body = response.json()
    assert body == {"detail": "The database is temporarily unavailable. Please try again."}
    assert "secret-host" not in response.text
