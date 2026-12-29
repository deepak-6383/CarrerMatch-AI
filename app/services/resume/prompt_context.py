"""The parts of a parsed resume that are sent to the LLM, shared by every AI feature that reads resumes."""

import json
from typing import Any

from app.schemas.resume import ResumeData


def resume_for_prompt(data: ResumeData) -> dict[str, Any]:
    """Resume content without contact details (the LLM never needs them)."""
    return {
        "summary": data.summary,
        "technical_skills": data.skills.technical,
        "soft_skills": data.skills.soft,
        "experience": [
            {"role": item.job_title, "company": item.company, "from": item.start_date, "to": item.end_date, "bullets": item.highlights}
            for item in data.experience
        ],
        "education": [{"degree": e.degree, "field": e.field_of_study, "institution": e.institution} for e in data.education],
        "projects": [{"name": p.name, "description": p.description, "technologies": p.technologies} for p in data.projects],
        "certifications": [c.name for c in data.certifications if c.name],
    }


def resume_prompt_json(data: ResumeData) -> str:
    return json.dumps(resume_for_prompt(data), ensure_ascii=False, indent=1)
