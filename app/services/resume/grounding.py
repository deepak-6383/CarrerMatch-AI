"""Deterministic post-processing that keeps AI-extracted data grounded in the resume text.

A small local model can occasionally "hallucinate" (add a skill or an email address
that is not in the document). These checks compare the extracted values with the
original text and remove or correct anything that cannot be found there.
"""

import re

from app.schemas.resume import ContactInfo, ProjectItem, ResumeData
from app.services.text_utils import TextIndex, dedupe_terms, ground_terms

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# 10-15 digits with optional +, spaces, dots, dashes, brackets (avoids matching year ranges).
PHONE_RE = re.compile(r"\+?\(?\d[\d\s().-]{8,18}\d")
PROFILE_URL_RE = re.compile(r"(?:https?://)?(?:www\.)?(?:linkedin\.com|github\.com)/[^\s,|;)]+", re.IGNORECASE)


def _digits(value: str) -> str:
    return re.sub(r"\D", "", value)


def _url_core(url: str) -> str:
    return re.sub(r"^(https?://)?(www\.)?", "", url.strip().lower()).rstrip("/")


def _ground_contact(contact: ContactInfo, text: str, index: TextIndex) -> ContactInfo:
    email = contact.email
    if not email or email.lower() not in index.lower:
        match = EMAIL_RE.search(text)
        email = match.group(0) if match else None

    phone = contact.phone
    if not phone or len(_digits(phone)) < 10 or _digits(phone) not in index.digits:
        match = next((m for m in PHONE_RE.finditer(text) if 10 <= len(_digits(m.group(0))) <= 15), None)
        phone = match.group(0).strip() if match else None

    links = [link for link in contact.links if _url_core(link) and _url_core(link) in index.lower]
    links += [m.group(0) for m in PROFILE_URL_RE.finditer(text)]
    unique_links = list({_url_core(link): link for link in links}.values())

    return contact.model_copy(update={"email": email, "phone": phone, "links": unique_links[:10]})


def _ground_project(project: ProjectItem, technical_skills: list[str], index: TextIndex) -> ProjectItem:
    """Keep grounded technologies and add known skills named in the project description.

    Small models often leave `technologies` empty even when the description lists them;
    this fills the gap deterministically, using only evidence from the description itself.
    """
    technologies = ground_terms(project.technologies, index, "project technologies")
    if project.description:
        description_index = TextIndex(project.description)
        technologies += [s for s in technical_skills if description_index.contains_term(s)]
    return project.model_copy(update={"technologies": dedupe_terms(technologies)[:40]})


def ground_resume_data(data: ResumeData, text: str) -> ResumeData:
    """Return a copy of `data` where verifiable fields are checked against `text`."""
    index = TextIndex(text)

    skills = data.skills.model_copy(
        update={
            "technical": ground_terms(data.skills.technical, index, "technical skills"),
            # Soft skills are often demonstrated rather than literally named, so they are
            # only de-duplicated, not filtered.
            "soft": dedupe_terms(data.skills.soft),
        }
    )
    projects: list[ProjectItem] = [_ground_project(p, skills.technical, index) for p in data.projects]

    return data.model_copy(
        update={
            "contact": _ground_contact(data.contact, text, index),
            "skills": skills,
            "projects": projects,
        }
    )
