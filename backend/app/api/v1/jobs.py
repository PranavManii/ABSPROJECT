"""Background Jobs status & polling endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_project_access
from app.core.exceptions import NotFoundError
from app.db.models import BackgroundJob, User
from app.db.session import get_db
from app.schemas.workflows import JobResponse

router = APIRouter(prefix="/jobs", tags=["Background Jobs"])


@router.get("", response_model=list[JobResponse])
def list_jobs(
    project_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    require_project_access(project_id, user, db)
    jobs = (
        db.query(BackgroundJob)
        .filter(BackgroundJob.project_id == project_id)
        .order_by(BackgroundJob.created_at.desc())
        .all()
    )
    return [JobResponse.model_validate(j, from_attributes=True) for j in jobs]


@router.get("/{job_id}", response_model=JobResponse)
def get_job(
    job_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    job = db.query(BackgroundJob).filter(BackgroundJob.id == job_id).first()
    if not job:
        raise NotFoundError(f"Job '{job_id}' not found.")
    require_project_access(job.project_id, user, db)
    return JobResponse.model_validate(job, from_attributes=True)
