"""Authentication & API Key endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, record_audit_log
from app.core.exceptions import AuthenticationError, ConflictError
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    generate_api_key,
    hash_password,
    verify_password,
)
from app.db.models import APIKey, Project, User
from app.db.session import get_db
from app.ml.pretrained import ensure_pretrained_production_model
from app.schemas.auth import (
    APIKeyCreateRequest,
    APIKeyResponse,
    TokenRefreshRequest,
    TokenResponse,
    UserLoginRequest,
    UserRegisterRequest,
    UserResponse,
)

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/register", response_model=TokenResponse, status_code=201)
def register(payload: UserRegisterRequest, db: Session = Depends(get_db)):
    existing = db.query(User).filter(User.email == payload.email.lower()).first()
    if existing:
        raise ConflictError("An account with this email already exists.")

    user = User(
        email=payload.email.lower(),
        full_name=payload.full_name,
        hashed_password=hash_password(payload.password),
        role="researcher",
    )
    db.add(user)
    db.flush()

    # Auto-create default isolated workspace project for new researcher
    default_project = Project(
        owner_id=user.id,
        name=f"{user.full_name} — Default Workspace",
        description="Default isolated research project",
    )
    db.add(default_project)
    db.commit()
    db.refresh(user)
    db.refresh(default_project)

    # Pre-register compatible pretrained production model so new guest workspaces
    # do not fall back to training a 6-epoch experimental model on 32 compounds.
    ensure_pretrained_production_model(db, default_project.id)

    record_audit_log(db, user.id, default_project.id, "user_registered", "user", user.id)

    return TokenResponse(
        access_token=create_access_token(user.id, user.role),
        refresh_token=create_refresh_token(user.id, user.role),
        user=UserResponse.model_validate(user, from_attributes=True),
    )


@router.post("/login", response_model=TokenResponse)
def login(payload: UserLoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == payload.email.lower()).first()
    if not user or not verify_password(payload.password, user.hashed_password):
        raise AuthenticationError("Invalid email or password.")
    if not user.is_active:
        raise AuthenticationError("Account is disabled.")

    return TokenResponse(
        access_token=create_access_token(user.id, user.role),
        refresh_token=create_refresh_token(user.id, user.role),
        user=UserResponse.model_validate(user, from_attributes=True),
    )


@router.post("/refresh", response_model=TokenResponse)
def refresh_token(payload: TokenRefreshRequest, db: Session = Depends(get_db)):
    claims = decode_token(payload.refresh_token, expected_type="refresh")
    user = db.query(User).filter(User.id == claims["sub"], User.is_active.is_(True)).first()
    if not user:
        raise AuthenticationError("User not found or inactive.")
    return TokenResponse(
        access_token=create_access_token(user.id, user.role),
        refresh_token=create_refresh_token(user.id, user.role),
        user=UserResponse.model_validate(user, from_attributes=True),
    )


@router.get("/me", response_model=UserResponse)
def get_me(user: User = Depends(get_current_user)):
    return UserResponse.model_validate(user, from_attributes=True)


@router.post("/api-keys", response_model=APIKeyResponse, status_code=201)
def create_api_key(
    payload: APIKeyCreateRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    raw_key, key_hash = generate_api_key()
    rec = APIKey(
        user_id=user.id,
        name=payload.name,
        key_prefix=raw_key[:10],
        key_hash=key_hash,
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return APIKeyResponse(
        id=rec.id,
        name=rec.name,
        key_prefix=rec.key_prefix,
        raw_key=raw_key,
        is_active=rec.is_active,
        created_at=rec.created_at,
    )
