"""User lookup shared by the REST API and the MCP server."""

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.user import User


async def get_or_create_user(session: AsyncSession, email: str) -> User:
    """Return the user with this email, creating it on first use.

    ON CONFLICT DO NOTHING makes this safe when two first requests arrive at the same time.
    """
    user = await session.scalar(select(User).where(User.email == email))
    if user is None:
        await session.execute(insert(User).values(email=email).on_conflict_do_nothing(index_elements=["email"]))
        await session.commit()
        user = await session.scalar(select(User).where(User.email == email))
    assert user is not None
    return user
