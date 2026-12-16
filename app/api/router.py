"""Aggregates all feature routers under the versioned API prefix."""

from fastapi import APIRouter

from app.api.routes import health, job_descriptions, llm, matches, resumes

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(llm.router)
api_router.include_router(resumes.router)
api_router.include_router(job_descriptions.router)
api_router.include_router(matches.router)
