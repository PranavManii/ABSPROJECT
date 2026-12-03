"""Authentication, User, API Key, and Project schemas."""

from __future__ import annotations

from datetime import datetime
from pydantic import BaseModel, Field


class UserRegisterRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    full_name: str = Field(..., min_length=1, max_length=255)
    password: str = Field(..., min_length=8, max_length=128)


class UserLoginRequest(BaseModel):
    email: str
    password: str


class TokenRefreshRequest(BaseModel):
    refresh_token: str


class UserResponse(BaseModel):
    id: str
    email: str
    full_name: str
    role: str
    is_active: bool
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    user: UserResponse


class APIKeyCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=128)


class APIKeyResponse(BaseModel):
    id: str
    name: str
    key_prefix: str
    raw_key: str | None = None
    is_active: bool
    created_at: datetime


class ProjectCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    description: str | None = None


class ProjectResponse(BaseModel):
    id: str
    owner_id: str
    name: str
    description: str | None
    isolation_mode: str
    created_at: datetime
