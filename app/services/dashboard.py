"""Dashboard analytics (SOW Module 10): counts, averages, skill gaps and recent activity for one user.

Pure database reads with no AI. A personal job search holds at most a few hundred rows, so
simple aggregate queries are fast enough; each section uses its own small query.
"""

import uuid
from collections import defaultdict

from sqlalchemy import Integer, cast, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload

from app.db.base import ParseStatus
from app.db.models.interview import InterviewQuestion, InterviewSession
from app.db.models.job_application import ApplicationStatus, ApplicationStatusEvent, JobApplication
from app.db.models.job_description import JobDescription
from app.db.models.match_result import MatchResult
from app.db.models.resume import Resume
from app.db.models.resume_analysis import ResumeAnalysis
from app.schemas.dashboard import (
    Activity,
    ApplicationOverview,
    DashboardData,
    InterviewOverview,
    JobOverview,
    LatestResume,
    MatchBrief,
    MatchOverview,
    ResumeOverview,
    SkillGap,
    SkillGapOverview,
)
from app.schemas.match import MatchResultData
from app.services.text_utils import normalize_term

RECENT_MATCHES = 5
MAX_SKILL_GAPS = 8
MAX_ACTIVITIES = 10
RATINGS = ("excellent", "good", "fair", "low")
SUBMITTED = {ApplicationStatus.APPLIED, ApplicationStatus.INTERVIEWING, ApplicationStatus.OFFER, ApplicationStatus.ACCEPTED}
INTERVIEWED = {ApplicationStatus.INTERVIEWING, ApplicationStatus.OFFER, ApplicationStatus.ACCEPTED}
ACTIVE = {ApplicationStatus.APPLIED, ApplicationStatus.INTERVIEWING, ApplicationStatus.OFFER}


def _job_label(title: str | None, company: str | None) -> str:
    return " at ".join(filter(None, [title, company])) or "Untitled job description"


def _brief(match: MatchResult) -> MatchBrief:
    return MatchBrief(
        id=match.id,
        job_title=match.job_title,
        company_name=match.company_name,
        resume_filename=match.resume_filename,
        overall_score=match.overall_score,
        rating=match.rating,
        updated_at=match.updated_at,
    )


class DashboardService:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get(self, user_id: uuid.UUID) -> DashboardData:
        resumes, latest_parsed = await self._resumes(user_id)
        return DashboardData(
            resumes=resumes,
            jobs=await self._jobs(user_id),
            matches=await self._matches(user_id),
            applications=await self._applications(user_id),
            skill_gaps=await self._skill_gaps(user_id, latest_parsed),
            interviews=await self._interviews(user_id),
            recent_activity=await self._activity(user_id),
        )

    async def _count_by_status(self, model: type[Resume] | type[JobDescription], user_id: uuid.UUID) -> tuple[int, int]:
        rows = (await self._session.execute(select(model.status, func.count()).where(model.user_id == user_id).group_by(model.status))).all()
        counts = {status: count for status, count in rows}
        return sum(counts.values()), counts.get(ParseStatus.PARSED, 0)

    async def _resumes(self, user_id: uuid.UUID) -> tuple[ResumeOverview, Resume | None]:
        total, analyzed = await self._count_by_status(Resume, user_id)
        newest = select(Resume).where(Resume.user_id == user_id).order_by(Resume.created_at.desc()).limit(1)
        latest = await self._session.scalar(newest)
        latest_parsed = await self._session.scalar(newest.where(Resume.status == ParseStatus.PARSED))
        latest_out = None
        if latest is not None:
            analysis = await self._session.scalar(select(ResumeAnalysis).where(ResumeAnalysis.resume_id == latest.id))
            latest_out = LatestResume(
                id=latest.id,
                filename=latest.original_filename,
                status=latest.status,
                uploaded_at=latest.created_at,
                quality_score=analysis.overall_score if analysis else None,
                quality_is_stale=bool(analysis and latest.updated_at > analysis.updated_at),
            )
        return ResumeOverview(total=total, analyzed=analyzed, latest=latest_out), latest_parsed

    async def _jobs(self, user_id: uuid.UUID) -> JobOverview:
        total, analyzed = await self._count_by_status(JobDescription, user_id)
        return JobOverview(total=total, analyzed=analyzed)

    async def _matches(self, user_id: uuid.UUID) -> MatchOverview:
        total, average = (
            await self._session.execute(
                select(func.count(), func.avg(MatchResult.overall_score)).where(MatchResult.user_id == user_id)
            )
        ).one()
        rating = MatchResult.result["rating"].astext
        by_rating = dict.fromkeys(RATINGS, 0)
        for value, count in (
            await self._session.execute(select(rating, func.count()).where(MatchResult.user_id == user_id).group_by(rating))
        ).all():
            if value in by_rating:
                by_rating[value] = count

        with_documents = select(MatchResult).options(joinedload(MatchResult.resume), joinedload(MatchResult.job_description))
        mine = with_documents.where(MatchResult.user_id == user_id)
        recent = (await self._session.scalars(mine.order_by(MatchResult.updated_at.desc()).limit(RECENT_MATCHES))).all()
        best = await self._session.scalar(mine.order_by(MatchResult.overall_score.desc(), MatchResult.updated_at.desc()).limit(1))
        return MatchOverview(
            total=total,
            average_score=round(average) if average is not None else None,
            best=_brief(best) if best else None,
            recent=[_brief(m) for m in recent],
            by_rating=by_rating,
        )

    async def _applications(self, user_id: uuid.UUID) -> ApplicationOverview:
        rows = (
            await self._session.execute(
                select(JobApplication.status, func.count()).where(JobApplication.user_id == user_id).group_by(JobApplication.status)
            )
        ).all()
        by_status = {status.value: 0 for status in ApplicationStatus} | {status: count for status, count in rows}

        # "Ever reached" counts come from the status history, so a rejected application that was
        # interviewed still counts as an interview opportunity.
        reached = (
            await self._session.execute(
                select(ApplicationStatusEvent.application_id, ApplicationStatusEvent.to_status)
                .join(JobApplication)
                .where(JobApplication.user_id == user_id)
                .distinct()
            )
        ).all()
        statuses_by_app: dict[uuid.UUID, set[str]] = defaultdict(set)
        for application_id, status in reached:
            statuses_by_app[application_id].add(status)

        return ApplicationOverview(
            total=sum(by_status.values()),
            by_status=by_status,
            saved=by_status[ApplicationStatus.SAVED],
            applied=sum(1 for s in statuses_by_app.values() if s & SUBMITTED),
            interview_opportunities=sum(1 for s in statuses_by_app.values() if s & INTERVIEWED),
            accepted=by_status[ApplicationStatus.ACCEPTED],
            rejected=by_status[ApplicationStatus.REJECTED],
            active=sum(by_status[s] for s in ACTIVE),
        )

    async def _skill_gaps(self, user_id: uuid.UUID, resume: Resume | None) -> SkillGapOverview:
        """Mandatory skills missing from the latest parsed resume, across all jobs it was matched with."""
        if resume is None:
            return SkillGapOverview(resume_filename=None, jobs_compared=0, gaps=[])
        matches = (
            await self._session.scalars(
                select(MatchResult)
                .options(joinedload(MatchResult.job_description))
                .where(MatchResult.user_id == user_id, MatchResult.resume_id == resume.id)
            )
        ).all()
        spelling: dict[str, str] = {}
        jobs_by_skill: dict[str, list[str]] = defaultdict(list)
        for match in matches:
            job = _job_label(match.job_title, match.company_name)
            seen: set[str] = set()
            for skill in MatchResultData.model_validate(match.result).missing_skills:
                key = normalize_term(skill.skill)
                if skill.importance != "mandatory" or not key or key in seen:
                    continue
                seen.add(key)
                spelling.setdefault(key, skill.skill)
                jobs_by_skill[key].append(job)
        ranked = sorted(jobs_by_skill.items(), key=lambda item: (-len(item[1]), spelling[item[0]].lower()))
        return SkillGapOverview(
            resume_filename=resume.original_filename,
            jobs_compared=len(matches),
            gaps=[SkillGap(skill=spelling[key], job_count=len(jobs), jobs=jobs[:3]) for key, jobs in ranked[:MAX_SKILL_GAPS]],
        )

    async def _interviews(self, user_id: uuid.UUID) -> InterviewOverview:
        total = await self._session.scalar(select(func.count()).select_from(InterviewSession).where(InterviewSession.user_id == user_id))
        score = cast(InterviewQuestion.evaluation["score"].astext, Integer)
        answered, average = (
            await self._session.execute(
                select(func.count(), func.avg(score))
                .join(InterviewSession)
                .where(InterviewSession.user_id == user_id, InterviewQuestion.evaluation.is_not(None))
            )
        ).one()
        return InterviewOverview(
            total=total or 0, answered_questions=answered, average_score=round(average) if average is not None else None
        )

    async def _activity(self, user_id: uuid.UUID) -> list[Activity]:
        """The latest events of every kind, merged newest first."""
        n = MAX_ACTIVITIES
        items: list[Activity] = []

        for r in await self._session.scalars(select(Resume).where(Resume.user_id == user_id).order_by(Resume.created_at.desc()).limit(n)):
            items.append(Activity(kind="resume_uploaded", title="Resume uploaded", detail=r.original_filename, at=r.created_at, link=f"/resumes/{r.id}"))

        analyses = await self._session.scalars(
            select(ResumeAnalysis).options(joinedload(ResumeAnalysis.resume))
            .where(ResumeAnalysis.user_id == user_id).order_by(ResumeAnalysis.updated_at.desc()).limit(n)
        )  # fmt: skip
        for a in analyses:
            items.append(
                Activity(
                    kind="resume_analyzed", title=f"Resume quality scored {a.overall_score}/100",
                    detail=a.resume.original_filename, at=a.updated_at, link=f"/resumes/{a.resume_id}",
                )  # fmt: skip
            )

        jobs = await self._session.scalars(
            select(JobDescription).where(JobDescription.user_id == user_id).order_by(JobDescription.created_at.desc()).limit(n)
        )
        for j in jobs:
            items.append(Activity(kind="job_added", title="Job description added", detail=_job_label(j.job_title, j.company_name), at=j.created_at, link=f"/jobs/{j.id}"))

        matches = await self._session.scalars(
            select(MatchResult).options(joinedload(MatchResult.resume), joinedload(MatchResult.job_description))
            .where(MatchResult.user_id == user_id).order_by(MatchResult.updated_at.desc()).limit(n)
        )  # fmt: skip
        for m in matches:
            items.append(
                Activity(
                    kind="match_computed", title=f"Match scored {m.overall_score}/100",
                    detail=_job_label(m.job_title, m.company_name), at=m.updated_at, link=f"/matches/{m.id}",
                )  # fmt: skip
            )

        events = (
            await self._session.execute(
                select(ApplicationStatusEvent, JobApplication.job_title, JobApplication.company_name)
                .join(JobApplication)
                .where(JobApplication.user_id == user_id)
                .order_by(ApplicationStatusEvent.created_at.desc())
                .limit(n)
            )
        ).all()
        for event, title, company in events:
            verb = "Application tracked as" if event.from_status is None else "Application moved to"
            items.append(
                Activity(
                    kind="application_status", title=f"{verb} {event.to_status}", detail=f"{title} at {company}",
                    at=event.created_at, link=f"/applications/{event.application_id}",
                )  # fmt: skip
            )

        interviews = await self._session.scalars(
            select(InterviewSession).options(joinedload(InterviewSession.job_description))
            .where(InterviewSession.user_id == user_id).order_by(InterviewSession.created_at.desc()).limit(n)
        )  # fmt: skip
        for i in interviews:
            job = i.job_description
            items.append(
                Activity(
                    kind="interview_started", title="Mock interview started",
                    detail=_job_label(job.job_title, job.company_name) if job else "General interview",
                    at=i.created_at, link=f"/interviews/{i.id}",
                )  # fmt: skip
            )

        items.sort(key=lambda a: a.at, reverse=True)
        return items[:n]

