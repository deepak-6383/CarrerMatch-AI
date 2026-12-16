"""Builders for test data. PDFs are generated in code, so no real resumes live in the repo."""

import pymupdf

# A fictional resume used across tests.
SAMPLE_RESUME_TEXT = """Priya Sharma
Bengaluru, India | priya.sharma.dev@example.com | +91 98765 43210
linkedin.com/in/priya-sharma-dev | github.com/priyasharma-dev

PROFESSIONAL SUMMARY
Backend developer with 3 years of experience building REST APIs and data pipelines in Python.

SKILLS
Python, FastAPI, Django, PostgreSQL, Docker, NodeJS, React, Git, AWS
Communication, Team leadership

EXPERIENCE
Software Engineer - Acme Analytics Pvt Ltd, Bengaluru
Jun 2022 - Present
- Built REST APIs with FastAPI serving 2 million requests per day.
- Reduced PostgreSQL query latency by 40% through indexing and query tuning.

Junior Developer - BrightApps, Pune
Jul 2021 - May 2022
- Developed internal dashboards using React and Django.

EDUCATION
B.Tech in Computer Science, Vellore Institute of Technology, 2017 - 2021, CGPA 8.6/10

PROJECTS
Expense Tracker - A personal finance app built with Django and PostgreSQL.

CERTIFICATIONS
AWS Certified Cloud Practitioner - Amazon Web Services, 2023
"""


# A fictional job description. It partly overlaps with SAMPLE_RESUME_TEXT on purpose,
# so the matching engine (Phase 4) has matched, missing and preferred skills to work with.
SAMPLE_JOB_DESCRIPTION = """Senior Backend Engineer (Python)
Nimbus Fintech - Bengaluru, India (Hybrid)

About the role
Nimbus Fintech is looking for a Senior Backend Engineer to build the APIs behind our payments platform.

Responsibilities
- Design, build and maintain scalable REST APIs using Python and FastAPI.
- Own PostgreSQL schema design and query performance.
- Build event-driven services with Kafka.
- Mentor junior engineers and review code.

Requirements
- 4-6 years of professional experience in backend development.
- Strong proficiency in Python and FastAPI.
- Hands-on experience with PostgreSQL and Redis.
- Experience with Docker and CI/CD pipelines.
- Good communication skills.

Nice to have
- Kubernetes
- AWS
- Experience designing distributed systems in a regulated (fintech) environment.

Education
- Bachelor's degree in Computer Science or a related field.
"""


def make_pdf(text: str = SAMPLE_RESUME_TEXT, pages: int = 1, password: str | None = None) -> bytes:
    """Create an in-memory PDF with `text` on every page."""
    doc = pymupdf.open()
    for _ in range(pages):
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=9)
    if password:
        data = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw=password, owner_pw=password)
    else:
        data = doc.tobytes()
    doc.close()
    return data


# What the parsers extract from the samples above (as produced by the Phase 2/3 live tests),
# so matching can be tested without calling the LLM.
SAMPLE_RESUME_DATA = {
    "contact": {"full_name": "Priya Sharma", "email": "priya.sharma.dev@example.com", "location": "Bengaluru, India"},
    "summary": "Backend developer with 3 years of experience building REST APIs and data pipelines in Python.",
    "skills": {
        "technical": ["Python", "FastAPI", "Django", "PostgreSQL", "Docker", "NodeJS", "React", "Git", "AWS"],
        "soft": ["Communication", "Team leadership"],
    },
    "experience": [
        {
            "job_title": "Software Engineer",
            "company": "Acme Analytics Pvt Ltd",
            "start_date": "Jun 2022",
            "end_date": "Present",
            "highlights": [
                "Built REST APIs with FastAPI serving 2 million requests per day.",
                "Reduced PostgreSQL query latency by 40% through indexing and query tuning.",
            ],
        },
        {
            "job_title": "Junior Developer",
            "company": "BrightApps",
            "start_date": "Jul 2021",
            "end_date": "May 2022",
            "highlights": ["Developed internal dashboards using React and Django."],
        },
    ],
    "education": [
        {"degree": "B.Tech", "field_of_study": "Computer Science", "institution": "Vellore Institute of Technology"}
    ],
    "projects": [
        {
            "name": "Expense Tracker",
            "description": "A personal finance app built with Django and PostgreSQL.",
            "technologies": ["Django", "PostgreSQL"],
        }
    ],
    "certifications": [{"name": "AWS Certified Cloud Practitioner", "issuer": "Amazon Web Services", "date": "2023"}],
}

SAMPLE_JOB_DATA = {
    "job_title": "Senior Backend Engineer (Python)",
    "company_name": "Nimbus Fintech",
    "location": "Bengaluru, India (Hybrid)",
    "experience": {"min_years": 4, "max_years": 6, "description": "4-6 years of professional experience"},
    "mandatory_skills": ["Python", "FastAPI", "PostgreSQL", "Redis", "Docker", "CI/CD", "communication"],
    "preferred_skills": ["Kubernetes", "AWS"],
    "education_requirements": ["Bachelor's degree in Computer Science or a related field"],
    "responsibilities": [
        "Design, build and maintain scalable REST APIs using Python and FastAPI.",
        "Own PostgreSQL schema design and query performance.",
        "Build event-driven services with Kafka.",
        "Mentor junior engineers and review code.",
    ],
    "technical_qualifications": ["Experience designing distributed systems in a regulated (fintech) environment."],
}
