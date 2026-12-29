"""Helpers for integration tests that use the real database."""

import asyncio
import hashlib
import re
import uuid
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.models.user import User
from app.db.session import create_engine, create_session_factory
from app.services.llm.exceptions import LLMError
from app.services.llm.ollama_client import ChatResult

T = TypeVar("T")


class FakeLLM:
    """Deterministic stand-in for Ollama: returns `content`, or raises `error` if set.

    `responses` (if not empty) is used first, one item per chat call, for flows that make several calls.
    """

    model = "fake-chat"
    embedding_model = "fake-embed"

    def __init__(self) -> None:
        self.content = "{}"
        self.responses: list[str] = []
        self.error: LLMError | None = None
        self.embed_error: LLMError | None = None

    async def chat(self, prompt: str, system: str | None = None, **kwargs: Any) -> ChatResult:
        if self.error:
            raise self.error
        content = self.responses.pop(0) if self.responses else self.content
        return ChatResult(model="fake", content=content, duration_ms=1, prompt_tokens=1, completion_tokens=1)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Hashed bag-of-words vectors: deterministic; texts similar only if they share words."""
        if self.embed_error:
            raise self.embed_error
        vectors = []
        for text in texts:
            vector = [0.0] * 768  # same size as the real model: the database column enforces it
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 768] += 1.0
            vectors.append(vector)
        return vectors


def run_db(work: Callable[[AsyncSession], Awaitable[T]]) -> T:
    """Run a DB operation from a synchronous test, on its own engine and event loop."""

    async def runner() -> T:
        engine = create_engine(get_settings())
        try:
            async with create_session_factory(engine)() as session:
                return await work(session)
        finally:
            await engine.dispose()

    return asyncio.run(runner())


def create_user() -> User:
    async def work(session: AsyncSession) -> User:
        user = User(email=f"test-{uuid.uuid4().hex}@careermatch.test")
        session.add(user)
        await session.commit()
        return user

    return run_db(work)


def delete_user(user_id: uuid.UUID) -> None:
    """Delete a test user; ON DELETE CASCADE removes everything the user owns."""

    async def work(session: AsyncSession) -> None:
        await session.execute(delete(User).where(User.id == user_id))
        await session.commit()

    run_db(work)
