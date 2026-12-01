"""Application exception hierarchy and FastAPI global exception handlers."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from app.core.logging import request_id_ctx

logger = logging.getLogger(__name__)


class AppError(Exception):
    """Base domain/application error with HTTP status and machine-readable code."""

    def __init__(
        self,
        detail: str,
        *,
        status_code: int = status.HTTP_400_BAD_REQUEST,
        code: str = "app_error",
    ) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code
        self.code = code


class BadRequestError(AppError):
    def __init__(self, detail: str, code: str = "bad_request") -> None:
        super().__init__(detail, status_code=status.HTTP_400_BAD_REQUEST, code=code)


class ForbiddenError(AppError):
    def __init__(self, detail: str, code: str = "forbidden") -> None:
        super().__init__(detail, status_code=status.HTTP_403_FORBIDDEN, code=code)


class NotFoundError(AppError):
    def __init__(self, detail: str, code: str = "not_found") -> None:
        super().__init__(detail, status_code=status.HTTP_404_NOT_FOUND, code=code)


class ConflictError(AppError):
    def __init__(self, detail: str, code: str = "conflict") -> None:
        super().__init__(detail, status_code=status.HTTP_409_CONFLICT, code=code)


class UpstreamRateLimitError(AppError):
    def __init__(self, detail: str, code: str = "upstream_rate_limit") -> None:
        super().__init__(detail, status_code=status.HTTP_429_TOO_MANY_REQUESTS, code=code)


class UpstreamServiceError(AppError):
    def __init__(self, detail: str, code: str = "upstream_service_error") -> None:
        super().__init__(detail, status_code=status.HTTP_502_BAD_GATEWAY, code=code)


def register_exception_handlers(app: FastAPI) -> None:
    """Attach global exception handlers preserving frontend-compatible `detail` field."""

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None) or request_id_ctx.get()
        logger.warning("AppError [%s] (%s): %s", exc.code, exc.status_code, exc.detail)
        return JSONResponse(
            status_code=exc.status_code,
            headers={"X-Request-ID": req_id},
            content={
                "detail": exc.detail,
                "code": exc.code,
                "request_id": req_id,
            },
        )

    @app.exception_handler(Exception)
    async def handle_unhandled_error(request: Request, exc: Exception) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None) or request_id_ctx.get()
        logger.exception("Unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            headers={"X-Request-ID": req_id},
            content={
                "detail": "服务器内部错误，请稍后重试",
                "code": "internal_server_error",
                "request_id": req_id,
            },
        )
