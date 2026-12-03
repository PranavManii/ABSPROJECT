"""Domain-specific exception hierarchy for PharmaIntelligence."""

from __future__ import annotations

from typing import Any


class PharmaIntelligenceError(Exception):
    """Base application error."""

    status_code: int = 500
    error_code: str = "INTERNAL_ERROR"

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ValidationError(PharmaIntelligenceError):
    status_code = 422
    error_code = "VALIDATION_ERROR"


class MolecularValidationError(ValidationError):
    error_code = "INVALID_MOLECULE"


class AuthenticationError(PharmaIntelligenceError):
    status_code = 401
    error_code = "AUTHENTICATION_FAILED"


class AuthorizationError(PharmaIntelligenceError):
    status_code = 403
    error_code = "FORBIDDEN"


class NotFoundError(PharmaIntelligenceError):
    status_code = 404
    error_code = "NOT_FOUND"


class ConflictError(PharmaIntelligenceError):
    status_code = 409
    error_code = "CONFLICT"


class DataLeakageError(PharmaIntelligenceError):
    status_code = 400
    error_code = "DATA_LEAKAGE_DETECTED"


class ModelNotReadyError(PharmaIntelligenceError):
    status_code = 409
    error_code = "MODEL_NOT_READY"
