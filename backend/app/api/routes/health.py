"""Liveness (/health) and readiness (/ready) probe endpoints."""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, status
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.core.config import get_settings
from app.core.database import engine
from app.infrastructure.cache import cache

logger = logging.getLogger(__name__)
router = APIRouter(tags=["health"])


def _check_postgres() -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:
        logger.warning("Readiness check failed for postgres: %s", exc)
        return False


def _check_redis() -> bool:
    try:
        return cache.ping()
    except Exception as exc:
        logger.warning("Readiness check failed for redis: %s", exc)
        return False


@router.get("/health")
async def health_check() -> dict[str, str]:
    """Liveness probe — confirms the application process is responsive."""
    settings = get_settings()
    return {
        "status": "ok",
        "service": settings.app_name,
        "env": settings.env,
    }


@router.get("/ready")
async def readiness_check() -> JSONResponse:
    """Readiness probe — verifies PostgreSQL and Redis connectivity."""
    pg_ok, redis_ok = await asyncio.gather(
        asyncio.to_thread(_check_postgres),
        asyncio.to_thread(_check_redis),
    )
    checks = {
        "postgres": "ok" if pg_ok else "error",
        "redis": "ok" if redis_ok else "error",
    }
    all_ok = pg_ok and redis_ok
    return JSONResponse(
        status_code=status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "status": "ready" if all_ok else "not_ready",
            "checks": checks,
        },
    )
