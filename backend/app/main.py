"""PharmaIntelligence FastAPI Application Entrypoint."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1.router import api_v1_router
from app.core.config import get_settings
from app.core.device import get_hardware_summary
from app.core.exceptions import PharmaIntelligenceError
from app.core.logging import configure_logging, correlation_id_ctx, get_logger
from app.db.session import init_db

configure_logging()
logger = get_logger("app.main")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    settings.ensure_directories()
    if settings.app_env == "production" and settings.secret_key.startswith("dev-only-insecure"):
        raise RuntimeError("Insecure default SECRET_KEY must be replaced when APP_ENV=production.")
    init_db()
    logger.info("PharmaIntelligence backend initialized.")
    yield
    logger.info("PharmaIntelligence backend shutting down.")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="PharmaIntelligence API",
        version="0.1.0",
        description=(
            "Research-grade AI Molecular Intelligence Platform powered by BioFusion-MoE "
            "for predicting HIA, HOB, and mechanistic pharmacokinetics. Intended strictly for "
            "computational research and early drug discovery screening."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def correlation_middleware(request: Request, call_next):
        cid = request.headers.get("X-Correlation-ID", str(uuid.uuid4()))
        token = correlation_id_ctx.set(cid)
        try:
            response = await call_next(request)
            response.headers["X-Correlation-ID"] = cid
            return response
        finally:
            correlation_id_ctx.reset(token)

    @app.exception_handler(PharmaIntelligenceError)
    async def domain_exception_handler(_request: Request, exc: PharmaIntelligenceError):
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error_code": exc.error_code,
                "message": exc.message,
                "details": exc.details,
                "correlation_id": correlation_id_ctx.get(),
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception):
        logger.exception("Unhandled server exception: %s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "error_code": "INTERNAL_ERROR",
                "message": str(exc) if settings.debug else "An internal error occurred.",
                "correlation_id": correlation_id_ctx.get(),
            },
        )

    @app.get("/health", tags=["System"])
    def health_check():
        return {
            "status": "healthy",
            "service": settings.app_name,
            "environment": settings.app_env,
        }

    @app.get("/ready", tags=["System"])
    def readiness_check():
        hw = get_hardware_summary()
        return {
            "status": "ready",
            "database_url_scheme": settings.database_url.split("://")[0],
            "neo4j_enabled": settings.neo4j_enabled,
            "celery_enabled": settings.use_celery,
            "execution_device": hw["resolved"],
            "hardware": {
                "device_name": hw["device_name"],
                "backend": hw["backend_name"],
                "cpu_threads": hw["cpu_threads"],
                "adaptive_batch_size": hw["adaptive_batch_size"],
                "torch_version": hw["torch_version"],
            },
        }

    app.include_router(api_v1_router, prefix=settings.api_v1_prefix)
    return app


app = create_app()
