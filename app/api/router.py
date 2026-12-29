"""Aggregates all feature routers under the versioned API prefix."""

from fastapi import APIRouter

from app.api.routes import (
    agent,
    applications,
    assistant,
    dashboard,
    health,
    interviews,
    job_descriptions,
    llm,
    matches,
    resume_analysis,
    resumes,
)

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(llm.router)
api_router.include_router(resumes.router)
api_router.include_router(resume_analysis.router)
api_router.include_router(job_descriptions.router)
api_router.include_router(matches.router)
api_router.include_router(assistant.router)
api_router.include_router(agent.router)
api_router.include_router(applications.router)
api_router.include_router(interviews.router)
api_router.include_router(dashboard.router)
