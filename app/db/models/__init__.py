"""ORM models. Import every model here so Alembic autogenerate can discover them."""

from app.db.models.job_description import JobDescription
from app.db.models.match_result import MatchResult
from app.db.models.resume import Resume
from app.db.models.user import User

__all__ = ["JobDescription", "MatchResult", "Resume", "User"]
