"""Unit tests for converting Neon/libpq URLs into asyncpg URLs."""

import pytest

from app.db.session import to_asyncpg_url

NEON_URL = (
    "postgresql://alice:s3cret@ep-cool-name-123.us-east-2.aws.neon.tech/neondb"
    "?sslmode=require&channel_binding=require"
)


def test_neon_url_is_converted_for_asyncpg() -> None:
    url, connect_args = to_asyncpg_url(NEON_URL)

    assert url.drivername == "postgresql+asyncpg"
    assert url.host == "ep-cool-name-123.us-east-2.aws.neon.tech"
    assert url.database == "neondb"
    assert url.password == "s3cret"
    assert "sslmode" not in url.query
    assert "channel_binding" not in url.query
    assert connect_args == {"ssl": "require"}


@pytest.mark.parametrize(
    "raw",
    [
        "postgres://u:p@localhost:5432/db",
        "postgresql://u:p@localhost:5432/db",
        "postgresql+asyncpg://u:p@localhost:5432/db",
    ],
)
def test_accepted_schemes_without_ssl(raw: str) -> None:
    url, connect_args = to_asyncpg_url(raw)
    assert url.drivername == "postgresql+asyncpg"
    assert url.port == 5432
    assert connect_args == {}


def test_unrelated_query_params_are_preserved() -> None:
    url, _ = to_asyncpg_url("postgresql://u:p@h/db?sslmode=require&application_name=careermatch")
    assert url.query == {"application_name": "careermatch"}


@pytest.mark.parametrize("raw", ["mysql://u:p@h/db", "sqlite:///local.db"])
def test_non_postgres_url_is_rejected(raw: str) -> None:
    with pytest.raises(ValueError, match="PostgreSQL"):
        to_asyncpg_url(raw)
