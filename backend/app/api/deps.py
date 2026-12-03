"""FastAPI dependencies: JWT / API Key authentication, RBAC, and strict project isolation."""

from __future__ import annotations

from datetime import datetime, timezone
from fastapi import Depends, Header
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.exceptions import AuthenticationError, AuthorizationError, NotFoundError
from app.core.security import decode_token, hash_api_key, has_permission
from app.db.models import APIKey, AuditLog, Project, ProjectMember, User
from app.db.session import get_db

bearer_scheme = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    db: Session = Depends(get_db),
) -> User:
    if credentials is not None:
        payload = decode_token(credentials.credentials, expected_type="access")
        user_id = payload.get("sub")
        user = db.query(User).filter(User.id == user_id, User.is_active.is_(True)).first()
        if not user:
            raise AuthenticationError("User not found or inactive.")
        return user

    if x_api_key:
        khash = hash_api_key(x_api_key)
        key_rec = db.query(APIKey).filter(APIKey.key_hash == khash, APIKey.is_active.is_(True)).first()
        if not key_rec:
            raise AuthenticationError("Invalid API key.")
        key_rec.last_used_at = datetime.now(timezone.utc)
        user = db.query(User).filter(User.id == key_rec.user_id, User.is_active.is_(True)).first()
        if not user:
            raise AuthenticationError("API key owner inactive.")
        db.commit()
        return user

    raise AuthenticationError("Missing Bearer token or X-API-Key header.")


def require_permission(permission: str):
    def _checker(user: User = Depends(get_current_user)) -> User:
        if not has_permission(user.role, permission):
            raise AuthorizationError(f"Role '{user.role}' lacks '{permission}' permission.")
        return user

    return _checker


def require_project_access(
    project_id: str,
    user: User,
    db: Session,
) -> Project:
    """Enforce project-level tenant isolation."""
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise NotFoundError(f"Project '{project_id}' not found.")
    if user.role == "admin" or project.owner_id == user.id:
        return project
    membership = (
        db.query(ProjectMember)
        .filter(ProjectMember.project_id == project_id, ProjectMember.user_id == user.id)
        .first()
    )
    if not membership:
        raise AuthorizationError("Access denied: you are not a member of this project.")
    return project


def record_audit_log(
    db: Session,
    user_id: str | None,
    project_id: str | None,
    action: str,
    resource_type: str,
    resource_id: str | None,
    details: dict | None = None,
) -> None:
    db.add(
        AuditLog(
            user_id=user_id,
            project_id=project_id,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            details_json=details or {},
        )
    )
    db.commit()
