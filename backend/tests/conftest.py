"""Shared pytest fixtures and test environment defaults."""

from __future__ import annotations

import os

# Set safe test defaults BEFORE importing app modules so Settings/SQLAlchemy initialize cleanly in CI.
os.environ.setdefault("ENV", "test")
os.environ.setdefault("JWT_SECRET_KEY", "test-secret-key-for-pytest-at-least-32-chars")
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/15")

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    """Provide a FastAPI TestClient with mocked startup DB init for hermetic unit tests."""
    from app.core.config import get_settings

    get_settings.cache_clear()
    import app.main as main_module

    monkeypatch.setattr(main_module, "init_db", lambda: None)
    monkeypatch.setattr(main_module, "close_db", lambda: None)
    monkeypatch.setattr(main_module.cache, "close", lambda: None)

    test_app = main_module.create_app()
    with TestClient(test_app, raise_server_exceptions=False) as tc:
        yield tc
