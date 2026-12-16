"""Structured skill matching: compare each job skill with the resume, with evidence."""

from dataclasses import dataclass

from app.schemas.match import Importance, SkillMatch
from app.schemas.resume import ResumeData
from app.services.matching.semantic import SKILL_SIMILARITY, SemanticIndex
from app.services.text_utils import TextIndex, core_words, line_containing

# Common abbreviations and alternative names, keyed by the compact form (no spaces/punctuation).
SKILL_ALIASES = {
    "postgres": "postgresql",
    "psql": "postgresql",
    "k8s": "kubernetes",
    "js": "javascript",
    "ts": "typescript",
    "amazonwebservices": "aws",
    "gcp": "googlecloud",
    "googlecloudplatform": "googlecloud",
    "msazure": "azure",
    "microsoftazure": "azure",
    "golang": "go",
    "reactjs": "react",
    "vuejs": "vue",
    "angularjs": "angular",
    "ml": "machinelearning",
    "dl": "deeplearning",
    "nlp": "naturallanguageprocessing",
    "llm": "largelanguagemodels",
    "llms": "largelanguagemodels",
    "genai": "generativeai",
    "oop": "objectorientedprogramming",
    "restapi": "restapis",
    "restfulapis": "restapis",
    "restfulapi": "restapis",
    "mongo": "mongodb",
}

# Credit towards the skill score per status.
SKILL_CREDIT = {"matched": 1.0, "partial": 0.5, "missing": 0.0}
IMPORTANCE_WEIGHT = {"mandatory": 1.0, "preferred": 0.5}


def skill_key(term: str) -> str:
    compact = "".join(core_words(term))
    return SKILL_ALIASES.get(compact, compact)


@dataclass(frozen=True)
class ResumeSkill:
    name: str
    source: str  # e.g. "Skills section", "Project: Expense Tracker"


def resume_skill_pool(resume: ResumeData) -> list[ResumeSkill]:
    pool = [ResumeSkill(s, "Skills section") for s in resume.skills.technical + resume.skills.soft]
    for project in resume.projects:
        pool += [ResumeSkill(t, f"Project: {project.name or 'unnamed'}") for t in project.technologies]
    return pool


def match_skill(
    skill: str,
    importance: Importance,
    pool: list[ResumeSkill],
    resume_text: str,
    resume_index: TextIndex,
    semantic: SemanticIndex,
) -> SkillMatch:
    key = skill_key(skill)
    words = set(core_words(skill))

    # 1. Same skill in the resume's skill lists (also via synonyms: "Postgres" = "PostgreSQL").
    for item in pool:
        if key and skill_key(item.name) == key:
            return SkillMatch(skill=skill, importance=importance, status="matched",
                              resume_evidence=f"{item.source}: {item.name}")  # fmt: skip

    # 2. Mentioned anywhere in the resume text (experience bullets, projects, certifications).
    for candidate in (skill, " ".join(core_words(skill))):
        span = resume_index.find(candidate) if candidate else None
        if span:
            return SkillMatch(skill=skill, importance=importance, status="matched",
                              resume_evidence=line_containing(resume_text, span))  # fmt: skip

    # 3. One name contains the other ("Docker" vs "Docker Compose", "CI/CD" vs "CI/CD pipelines").
    for item in pool:
        other = set(core_words(item.name))
        if words and other and words != other and (words < other or other < words):
            return SkillMatch(skill=skill, importance=importance, status="partial",
                              resume_evidence=f"{item.source}: {item.name}", related_resume_skill=item.name)  # fmt: skip

    # 4. Very high semantic similarity to a resume skill.
    best = semantic.best_match(skill, [item.name for item in pool])
    if best and best[1] >= SKILL_SIMILARITY:
        return SkillMatch(skill=skill, importance=importance, status="partial",
                          related_resume_skill=best[0], similarity=best[1])  # fmt: skip

    return SkillMatch(skill=skill, importance=importance, status="missing")


def skills_score(matches: list[SkillMatch]) -> float | None:
    """0-1 weighted share of the job's skills found in the resume (mandatory count double)."""
    total = sum(IMPORTANCE_WEIGHT[m.importance] for m in matches)
    if total == 0:
        return None
    earned = sum(IMPORTANCE_WEIGHT[m.importance] * SKILL_CREDIT[m.status] for m in matches)
    return earned / total
