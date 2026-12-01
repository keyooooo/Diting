"""FastAPI application factory and entrypoint."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.main import api_router
from app.core.config import get_settings
from app.core.database import close_db, init_db
from app.core.exceptions import register_exception_handlers
from app.core.logging import RequestContextMiddleware, setup_logging
from app.infrastructure.cache import cache

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    hf_dir = settings.configure_model_cache_env()
    logger.info("Starting %s (env=%s, hf_home=%s)", settings.app_name, settings.env, hf_dir)
    init_db()
    try:
        yield
    finally:
        logger.info("Shutting down %s — releasing connections", settings.app_name)
        cache.close()
        close_db()


def create_app() -> FastAPI:
    settings = get_settings()
    setup_logging(settings.log_level)
    settings.configure_model_cache_env()

    app = FastAPI(title=settings.app_name, lifespan=lifespan)

    # Pure ASGI request-id & timing middleware (SSE-safe, zero response buffering)
    app.add_middleware(RequestContextMiddleware)

    # Safe CORS: never pair allow_origins=["*"] with allow_credentials=True
    allow_credentials = "*" not in settings.cors_origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)

    # No-cache for frontend static files in dev mode
    if settings.env == "dev":
        @app.middleware("http")
        async def _no_cache(request, call_next):
            response = await call_next(request)
            path = request.url.path or ""
            if path == "/" or path.endswith((".html", ".js", ".css")):
                response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
                response.headers["Pragma"] = "no-cache"
                response.headers["Expires"] = "0"
            return response

    app.include_router(api_router)

    frontend_dir = settings.resolved_frontend_dir
    if frontend_dir.is_dir():
        @app.get("/")
        async def serve_index():
            return FileResponse(str(frontend_dir / "index.html"))

        app.mount("/", StaticFiles(directory=str(frontend_dir)), name="static")
    else:
        logger.warning("Frontend directory not found at %s; static UI disabled", frontend_dir)

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    _settings = get_settings()
    uvicorn.run(app, host=_settings.host, port=_settings.port)
