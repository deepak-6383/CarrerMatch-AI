"""Fixtures for integration tests: a throwaway user in the real database and a fake LLM."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_current_user, get_ollama_client
from app.core.config import get_settings
from app.db.models.user import User
from app.main import app
from tests.integration.helpers import FakeLLM, create_user, delete_user


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def test_user(client: TestClient, fake_llm: FakeLLM) -> Iterator[User]:
    """A fresh user for one test, with the API acting as that user and using the fake LLM.

    Deleting the user afterwards cascades to all their data, so tests leave nothing behind.
    """
    if get_settings().database_url is None:
        pytest.skip("DATABASE_URL is not set in backend/.env")
    user = create_user()
    app.dependency_overrides[get_current_user] = lambda: user
    app.dependency_overrides[get_ollama_client] = lambda: fake_llm
    yield user
    app.dependency_overrides.clear()
    delete_user(user.id)
