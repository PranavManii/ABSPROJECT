"""Project workspace isolation CRUD endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_permission, require_project_access
from app.db.models import Project, ProjectMember, User
from app.db.session import get_db
from app.ml.pretrained import ensure_pretrained_production_model
from app.schemas.auth import ProjectCreateRequest, ProjectResponse

router = APIRouter(prefix="/projects", tags=["Projects"])


@router.post("", response_model=ProjectResponse, status_code=201)
def create_project(
    payload: ProjectCreateRequest,
    user: User = Depends(require_permission("write")),
    db: Session = Depends(get_db),
):
    proj = Project(
        owner_id=user.id,
        name=payload.name,
        description=payload.description,
    )
    db.add(proj)
    db.commit()
    db.refresh(proj)
    ensure_pretrained_production_model(db, proj.id)
    return ProjectResponse.model_validate(proj, from_attributes=True)


@router.get("", response_model=list[ProjectResponse])
def list_projects(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if user.role == "admin":
        projects = db.query(Project).order_by(Project.created_at.desc()).all()
    else:
        member_pids = [
            m.project_id
            for m in db.query(ProjectMember).filter(ProjectMember.user_id == user.id).all()
        ]
        projects = (
            db.query(Project)
            .filter((Project.owner_id == user.id) | (Project.id.in_(member_pids)))
            .order_by(Project.created_at.desc())
            .all()
        )
    return [ProjectResponse.model_validate(p, from_attributes=True) for p in projects]


@router.get("/{project_id}", response_model=ProjectResponse)
def get_project(
    project_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    proj = require_project_access(project_id, user, db)
    return ProjectResponse.model_validate(proj, from_attributes=True)
