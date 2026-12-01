"""Spec 1 foundation tests: settings, model cache path, logging/request-id, probes, exceptions, static UI."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import REPO_ROOT, Settings, get_settings
from app.core.exceptions import NotFoundError


def test_settings_defaults_and_model_cache_inside_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """HF / embedding model caches must resolve inside project directory, never user home / C: drive."""
    monkeypatch.setenv("JWT_SECRET_KEY", "unit-test-secret-key-at-least-32-chars")
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("MODELS_DIR", raising=False)

    s = Settings(_env_file=None, repo_root=tmp_path)
    assert s.resolved_models_dir == (tmp_path / "models").resolve()
    assert s.resolved_hf_home == (tmp_path / "models" / "huggingface").resolve()

    hf_dir = s.configure_model_cache_env()
    assert hf_dir.is_dir()
    assert (hf_dir / "hub").is_dir()
    assert os.environ["HF_HOME"] == str(hf_dir)
    assert os.environ["SENTENCE_TRANSFORMERS_HOME"] == str(hf_dir)


def test_settings_cors_parsing_from_csv(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JWT_SECRET_KEY", "unit-test-secret-key-at-least-32-chars")
    s = Settings(_env_file=None, cors_origins="http://a.local, http://b.local")
    assert s.cors_origins == ["http://a.local", "http://b.local"]


def test_repo_root_finds_frontend_directory() -> None:
    assert (REPO_ROOT / "frontend" / "index.html").is_file()


def test_health_endpoint_and_request_id_header(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "x-request-id" in resp.headers
    assert len(resp.headers["x-request-id"]) >= 8

    # Custom incoming X-Request-ID should be echoed back
    custom = client.get("/health", headers={"X-Request-ID": "req-custom-42"})
    assert custom.headers["x-request-id"] == "req-custom-42"


def test_ready_endpoint_all_healthy(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    import app.api.routes.health as health_module

    monkeypatch.setattr(health_module, "_check_postgres", lambda: True)
    monkeypatch.setattr(health_module, "_check_redis", lambda: True)

    resp = client.get("/ready")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ready", "checks": {"postgres": "ok", "redis": "ok"}}


def test_ready_endpoint_degraded_returns_503(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    import app.api.routes.health as health_module

    monkeypatch.setattr(health_module, "_check_postgres", lambda: True)
    monkeypatch.setattr(health_module, "_check_redis", lambda: False)

    resp = client.get("/ready")
    assert resp.status_code == 503
    assert resp.json() == {"status": "not_ready", "checks": {"postgres": "ok", "redis": "error"}}


def test_global_exception_handlers() -> None:
    from fastapi import FastAPI

    from app.core.exceptions import register_exception_handlers
    from app.core.logging import RequestContextMiddleware

    app = FastAPI()
    app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(app)

    @app.get("/_test/not-found")
    async def _raise_not_found():
        raise NotFoundError("测试资源不存在")

    @app.get("/_test/boom")
    async def _raise_boom():
        raise RuntimeError("unexpected internal crash")

    with TestClient(app, raise_server_exceptions=False) as local_client:
        r1 = local_client.get("/_test/not-found")
        assert r1.status_code == 404
        body1 = r1.json()
        assert body1["detail"] == "测试资源不存在"
        assert body1["code"] == "not_found"
        assert body1["request_id"] == r1.headers["x-request-id"]

        r2 = local_client.get("/_test/boom")
        assert r2.status_code == 500
        body2 = r2.json()
        assert body2["code"] == "internal_server_error"
        assert "detail" in body2
        assert body2["request_id"] == r2.headers["x-request-id"]


def test_frontend_index_served(client: TestClient) -> None:
    get_settings.cache_clear()
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
