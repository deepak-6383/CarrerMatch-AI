"""End-to-end MCP tests: the real MCP SDK client calls every tool over HTTP, backed by the real
database (and a fake LLM for match embeddings).

Run with:  python -m pytest -m integration
"""

import asyncio
import uuid
from typing import Any

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.models.job_application import JobApplication
from app.db.session import create_engine, create_session_factory
from app.mcp_server.tools import ToolDeps
from tests.integration.helpers import FakeLLM, create_user, delete_user, run_db
from tests.integration.test_match_api import _insert_job, _insert_resume
from tests.mcp_helpers import FULL_TOKEN, READONLY_TOKEN, error_text, mcp_client, mcp_settings, running_mcp_app

pytestmark = pytest.mark.integration


def _insert_application(user_id: uuid.UUID) -> uuid.UUID:
    async def work(session: AsyncSession) -> uuid.UUID:
        application = JobApplication(user_id=user_id, company_name="Secret Co", job_title="Hidden Role", status="saved")
        session.add(application)
        await session.commit()
        return application.id

    return run_db(work)


async def _call(client: Any, tool: str, **args: Any) -> dict:
    result = await client.call_tool(tool, args)
    assert not result.is_error, f"{tool} failed: {[c.text for c in result.content]}"
    return result.structured_content


async def _scenario(email: str, resume_id: uuid.UUID, job_id: uuid.UUID, foreign_application: uuid.UUID) -> None:
    engine = create_engine(get_settings())
    try:
        deps = ToolDeps(mcp_settings(default_user_email=email), create_session_factory(engine), FakeLLM())
        async with running_mcp_app(deps) as app:
            async with mcp_client(app, FULL_TOKEN) as client:
                # Documents and matching (existing services through MCP)
                documents = await _call(client, "list_documents")
                assert [d["id"] for d in documents["resumes"]] == [str(resume_id)]
                assert [d["id"] for d in documents["job_descriptions"]] == [str(job_id)]

                match = await _call(client, "get_match_score", resume_id=str(resume_id), job_description_id=str(job_id))
                assert 0 <= match["overall_score"] <= 100
                assert match["reused_existing"] is False
                again = await _call(client, "get_match_score", resume_id=str(resume_id), job_description_id=str(job_id))
                assert again["reused_existing"] is True
                assert again["overall_score"] == match["overall_score"]

                missing = await client.call_tool(
                    "get_match_score", {"resume_id": str(resume_id), "job_description_id": str(uuid.uuid4())}
                )
                assert "Job description not found" in error_text(missing)

                # Application lifecycle
                created = await _call(
                    client, "create_application", job_description_id=str(job_id), resume_id=str(resume_id)
                )
                app_id = created["id"]
                assert created["job_title"] == "Senior Backend Engineer (Python)"
                assert created["status"] == "saved"

                duplicate = await client.call_tool("create_application", {"job_description_id": str(job_id)})
                assert "already exists" in error_text(duplicate)

                incomplete = await client.call_tool("create_application", {"company_name": "Only company"})
                assert "job_title" in error_text(incomplete)

                updated = await _call(client, "update_application_status", application_id=app_id, status="applied", note="Applied online")
                assert updated["status"] == "applied"
                assert updated["events"][-1]["note"] == "Applied online"

                invalid = await client.call_tool("update_application_status", {"application_id": app_id, "status": "saved"})
                assert "Cannot change status from 'applied' to 'saved'" in error_text(invalid)

                details = await _call(client, "update_application_details", application_id=app_id, follow_up_on="2027-02-01")
                assert details["follow_up_on"] == "2027-02-01"
                assert details["status"] == "applied"

                listed = await _call(client, "list_applications", status="applied")
                assert listed["count"] == 1 and listed["applications"][0]["id"] == app_id
                assert (await _call(client, "list_applications", status="offer"))["count"] == 0

                # Progress and interview practice (read-only)
                dashboard = await _call(client, "get_dashboard")
                assert dashboard["matches"]["total"] == 1 and dashboard["matches"]["average_score"] == match["overall_score"]
                assert dashboard["applications"]["applied"] == 1 and dashboard["applications"]["active"] == 1
                assert (await _call(client, "list_interviews"))["count"] == 0
                unknown_interview = await client.call_tool("get_interview", {"interview_id": str(uuid.uuid4())})
                assert "Interview not found" in error_text(unknown_interview)

                # Authorization: another user's application is invisible
                foreign = await client.call_tool("get_application", {"application_id": str(foreign_application)})
                assert "Application not found" in error_text(foreign)
                foreign_delete = await client.call_tool(
                    "delete_application", {"application_id": str(foreign_application), "confirm": True}
                )
                assert "Application not found" in error_text(foreign_delete)

                # Consequential operation: deletion needs explicit confirmation
                preview = await _call(client, "delete_application", application_id=app_id)
                assert preview["deleted"] is False and preview["requires_confirmation"] is True
                assert (await _call(client, "get_application", application_id=app_id))["id"] == app_id  # still there

                deleted = await _call(client, "delete_application", application_id=app_id, confirm=True)
                assert deleted["deleted"] is True
                gone = await client.call_tool("get_application", {"application_id": app_id})
                assert "Application not found" in error_text(gone)

            # Read-only token: can read, cannot write
            async with mcp_client(app, READONLY_TOKEN) as readonly:
                assert (await _call(readonly, "list_applications"))["count"] == 0
                refused = await readonly.call_tool("create_application", {"company_name": "A", "job_title": "B"})
                assert "Permission denied" in error_text(refused)
    finally:
        await engine.dispose()


def test_mcp_tools_end_to_end() -> None:
    if get_settings().database_url is None:
        pytest.skip("DATABASE_URL is not set in backend/.env")
    user, other = create_user(), create_user()
    try:
        resume_id, job_id = _insert_resume(user.id), _insert_job(user.id)
        foreign_application = _insert_application(other.id)
        asyncio.run(_scenario(user.email, resume_id, job_id, foreign_application))
    finally:
        delete_user(user.id)
        delete_user(other.id)
