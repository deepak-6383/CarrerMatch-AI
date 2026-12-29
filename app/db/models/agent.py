import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, utc_now


class AgentThread(TimestampMixin, Base):
    """One conversation with the career agent.

    `pending_action` holds a consequential action (e.g. a deletion) that the agent proposed
    and that waits for the user's explicit confirmation. Storing it here, not in memory,
    means a confirmation survives server restarts and is checked again before it runs.
    """

    __tablename__ = "agent_threads"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    title: Mapped[str] = mapped_column(String(200))
    pending_action: Mapped[dict[str, Any] | None] = mapped_column(JSONB)

    messages: Mapped[list["AgentMessage"]] = relationship(
        back_populates="thread", order_by="AgentMessage.created_at", lazy="raise", cascade="all, delete-orphan"
    )

    @property
    def has_pending_action(self) -> bool:
        return self.pending_action is not None


class AgentMessage(Base):
    """A message in an agent conversation. `data` keeps the structured tool results and the
    steps the agent took, so every reply can be traced back to what was actually computed."""

    __tablename__ = "agent_messages"
    __table_args__ = (CheckConstraint("role IN ('user', 'assistant')", name="role_valid"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    thread_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("agent_threads.id", ondelete="CASCADE"), index=True)
    role: Mapped[str] = mapped_column(String(20))
    content: Mapped[str] = mapped_column(Text)
    data: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, server_default=func.now()
    )

    thread: Mapped[AgentThread] = relationship(back_populates="messages", lazy="raise")
