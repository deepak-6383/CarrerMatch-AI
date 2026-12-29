"""ORM models. Import every model here so Alembic autogenerate can discover them."""

from app.db.models.agent import AgentMessage, AgentThread
from app.db.models.document_chunk import DocumentChunk
from app.db.models.interview import InterviewQuestion, InterviewSession
from app.db.models.job_application import ApplicationStatusEvent, JobApplication
from app.db.models.job_description import JobDescription
from app.db.models.match_result import MatchResult
from app.db.models.resume import Resume
from app.db.models.resume_analysis import ResumeAnalysis
from app.db.models.user import User

__all__ = [
    "AgentMessage",
    "AgentThread",
    "ApplicationStatusEvent",
    "DocumentChunk",
    "InterviewQuestion",
    "InterviewSession",
    "JobApplication",
    "JobDescription",
    "MatchResult",
    "Resume",
    "ResumeAnalysis",
    "User",
]
