"""Agent conversations: run the graph for a message or a confirmation, and persist the thread."""

import logging
import time
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.config import Settings
from app.core.exceptions import ConflictError, NotFoundError
from app.db.base import utc_now
from app.db.models.agent import AgentMessage, AgentThread
from app.schemas.agent import AgentChatRequest, AgentReply, PendingAction
from app.services.agent.graph import AGENT_GRAPH, AgentContext, AgentState, focus, result_data
from app.services.agent.planner import Planner
from app.services.agent.tools import AgentTools
from app.services.llm.ollama_client import OllamaClient

logger = logging.getLogger(__name__)

TITLE_MAX_CHARS = 80


class AgentService:
    def __init__(self, session: AsyncSession, llm: OllamaClient, settings: Settings) -> None:
        self._session = session
        self._settings = settings
        self._context_parts = (AgentTools(session, llm, settings), Planner(llm, num_ctx=settings.ollama_num_ctx))

    def _context(self, user_id: uuid.UUID) -> AgentContext:
        tools, planner = self._context_parts
        return AgentContext(user_id=user_id, tools=tools, planner=planner, settings=self._settings)

    async def chat(self, user_id: uuid.UUID, request: AgentChatRequest) -> AgentReply:
        thread = await self._get_thread(user_id, request.thread_id) if request.thread_id else None
        history = await self._history(thread.id) if thread else []
        recent = await self._recent_focus(thread.id) if thread else {}
        notes: list[str] = []
        if thread is not None and thread.pending_action is not None:
            notes.append("The action that was waiting for your confirmation has been cancelled.")

        state = await self._run(
            user_id,
            {
                "message": request.message,
                "history": history,
                "explicit_resume_id": request.resume_id,
                "explicit_job_id": request.job_description_id,
                "recent_resume_id": _uuid(recent.get("resume_id")),
                "recent_job_id": _uuid(recent.get("job_description_id")),
                "notes": notes,
                "steps": [],
            },
        )

        # Persist only after the run: a failed run (e.g. the LLM is down) leaves nothing half-saved.
        if thread is None:
            thread = AgentThread(id=uuid.uuid4(), user_id=user_id, title=request.message[:TITLE_MAX_CHARS])
            self._session.add(thread)
        pending: PendingAction | None = state.get("pending_action")
        thread.pending_action = pending.model_dump(mode="json") if pending else None
        return await self._save(thread, request.message, state)

    async def confirm(self, user_id: uuid.UUID, thread_id: uuid.UUID, approved: bool) -> AgentReply:
        thread = await self._get_thread(user_id, thread_id)
        if thread.pending_action is None:
            raise ConflictError("There is no action waiting for confirmation in this conversation.")
        try:
            pending = PendingAction.model_validate(thread.pending_action)
        except ValidationError:
            pending = None
        if pending is None or pending.expires_at <= datetime.now(UTC):
            thread.pending_action = None
            await self._session.commit()
            raise ConflictError("The confirmation has expired. Ask me again if you still want to do this.")

        state = await self._run(user_id, {"decision": approved, "pending_action": pending, "notes": [], "steps": []})
        thread.pending_action = None
        user_text = f"{'Confirmed' if approved else 'Cancelled'}: {pending.description}"
        return await self._save(thread, user_text, state)

    async def list_threads(self, user_id: uuid.UUID) -> list[AgentThread]:
        result = await self._session.scalars(
            select(AgentThread).where(AgentThread.user_id == user_id).order_by(AgentThread.updated_at.desc())
        )
        return list(result)

    async def get_thread_with_messages(self, user_id: uuid.UUID, thread_id: uuid.UUID) -> AgentThread:
        thread = await self._session.scalar(
            select(AgentThread)
            .options(selectinload(AgentThread.messages))
            .where(AgentThread.id == thread_id, AgentThread.user_id == user_id)
        )
        if thread is None:
            raise NotFoundError("Conversation not found.")
        return thread

    async def delete_thread(self, user_id: uuid.UUID, thread_id: uuid.UUID) -> None:
        thread = await self.get_thread_with_messages(user_id, thread_id)
        await self._session.delete(thread)
        await self._session.commit()

    # ---------- internals ----------

    async def _run(self, user_id: uuid.UUID, state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        result = await AGENT_GRAPH.ainvoke(state, context=self._context(user_id))
        logger.info(
            "Agent run: %s (%s) in %.1fs",
            " -> ".join(step.node for step in result.get("steps", [])),
            result.get("status"),
            time.perf_counter() - started,
        )
        return result

    async def _get_thread(self, user_id: uuid.UUID, thread_id: uuid.UUID) -> AgentThread:
        thread = await self._session.scalar(
            select(AgentThread).where(AgentThread.id == thread_id, AgentThread.user_id == user_id)
        )
        if thread is None:
            raise NotFoundError("Conversation not found.")
        return thread

    async def _history(self, thread_id: uuid.UUID) -> list[tuple[str, str]]:
        limit = self._settings.agent_history_messages
        if limit == 0:
            return []
        rows = await self._session.execute(
            select(AgentMessage.role, AgentMessage.content)
            .where(AgentMessage.thread_id == thread_id)
            .order_by(AgentMessage.created_at.desc())
            .limit(limit)
        )
        return [(role, content) for role, content in reversed(rows.all())]

    async def _recent_focus(self, thread_id: uuid.UUID) -> dict[str, str]:
        """The resume / job the most recent reply that had one was about."""
        rows = await self._session.scalars(
            select(AgentMessage.data)
            .where(AgentMessage.thread_id == thread_id, AgentMessage.role == "assistant")
            .order_by(AgentMessage.created_at.desc())
            .limit(self._settings.agent_history_messages or 1)
        )
        for data in rows:
            if data and data.get("focus"):
                return data["focus"]
        return {}

    async def _save(self, thread: AgentThread, user_text: str, state: dict[str, Any]) -> AgentReply:
        plan = state.get("plan")
        steps = state.get("steps", [])
        data = result_data(state)
        now = utc_now()
        thread.updated_at = now
        self._session.add_all(
            [
                AgentMessage(thread_id=thread.id, role="user", content=user_text, created_at=now),
                AgentMessage(
                    thread_id=thread.id,
                    role="assistant",
                    content=state["reply"],
                    # Strictly later than the user message, so the order is stable when sorting.
                    created_at=now + timedelta(microseconds=1),
                    data={
                        "intent": plan.intent.value if plan else None,
                        "status": state["status"],
                        "steps": [s.model_dump() for s in steps],
                        "focus": focus(state),
                        "results": data,
                    },
                ),
            ]
        )
        await self._session.commit()
        pending = thread.pending_action
        return AgentReply(
            thread_id=thread.id,
            status=state["status"],
            reply=state["reply"],
            intent=plan.intent if plan else None,
            pending_action=PendingAction.model_validate(pending) if pending else None,
            steps=steps,
            data=data,
        )


def _uuid(value: str | None) -> uuid.UUID | None:
    try:
        return uuid.UUID(value) if value else None
    except ValueError:
        return None
