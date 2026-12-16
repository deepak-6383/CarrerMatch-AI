"""Shared pytest fixtures."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client() -> Iterator[TestClient]:
    # The context manager runs the app's lifespan (startup/shutdown) like a real server.
    with TestClient(app) as test_client:
        yield test_client
