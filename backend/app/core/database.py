"""SQLAlchemy database engine and session lifecycle management."""

from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlmodel import SQLModel

from app.core.config import get_settings

_settings = get_settings()

engine = create_engine(
    _settings.database_url,
    pool_pre_ping=True,
)
SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
)


def init_db() -> None:
    """Create database tables if they do not yet exist."""
    SQLModel.metadata.create_all(bind=engine)


def close_db() -> None:
    """Dispose database connection pool on graceful shutdown."""
    engine.dispose()
