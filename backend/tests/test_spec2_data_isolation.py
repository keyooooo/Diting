"""Hermetic unit & integration tests for Spec 2: Data Model, Security Hardening & Multi-KB Isolation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, create_engine

from app.api.deps import _collection_name, escape_milvus_str, sanitize_filename
from app.core.security import RateLimiter, get_db, require_admin
from app.infrastructure.upload_jobs import DELETE_STEPS, UploadJobManager
from app.models import Document, KnowledgeBase, ParentChunk, User
from app.rag.parent_chunk_store import ParentChunkStore

# ── Helpers / Fakes ──────────────────────────────────────────────────────────


class FakeRedisCache:
    """In-memory stand-in for app.infrastructure.cache.RedisCache."""

    def __init__(self) -> None:
        self.store: dict[str, Any] = {}
        self.ttls: dict[str, int | None] = {}
        self.deleted_keys: list[str] = []

    def get_json(self, key: str) -> Any | None:
        return self.store.get(key)

    def set_json(self, key: str, value: Any, ttl: int | None = None) -> None:
        self.store[key] = value
        self.ttls[key] = ttl

    def mset_json(self, mapping: dict[str, Any], ttl: int | None = None) -> None:
        for k, v in mapping.items():
            self.set_json(k, v, ttl=ttl)

    def mget_json(self, keys: list[str]) -> dict[str, Any]:
        return {k: self.store[k] for k in keys if k in self.store}

    def delete(self, key: str) -> None:
        self.deleted_keys.append(key)
        self.store.pop(key, None)


class FakeRedisClient:
    """Minimal Redis client supporting INCR / EXPIRE / TTL for RateLimiter tests."""

    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.ttls: dict[str, int] = {}

    def incr(self, key: str) -> int:
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.counts[key]

    def expire(self, key: str, seconds: int) -> bool:
        self.ttls[key] = seconds
        return True

    def ttl(self, key: str) -> int:
        return self.ttls.get(key, -1)


@pytest.fixture
def db_session():
    """Fresh in-memory SQLite session with all SQLModel tables created."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(engine)
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = session_factory()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


# ── 1. Document & ParentChunk Multi-KB Isolation ─────────────────────────────


def test_document_unique_constraint_per_collection(db_session):
    """Same filename is allowed in different collections, but duplicate in the same collection fails."""
    doc_kb1 = Document(kb_id=1, collection_name="kb_1", filename="report.pdf", file_type=".pdf")
    doc_kb2 = Document(kb_id=2, collection_name="kb_2", filename="report.pdf", file_type=".pdf")
    db_session.add_all([doc_kb1, doc_kb2])
    db_session.commit()

    rows = db_session.query(Document).order_by(Document.collection_name).all()
    assert [(r.collection_name, r.filename) for r in rows] == [
        ("kb_1", "report.pdf"),
        ("kb_2", "report.pdf"),
    ]

    dup = Document(kb_id=1, collection_name="kb_1", filename="report.pdf", file_type=".pdf")
    db_session.add(dup)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_parent_chunk_store_collection_isolation(db_session, monkeypatch):
    """ParentChunkStore scopes upsert, get, delete_by_filename, and delete_by_collection by collection."""
    fake_cache = FakeRedisCache()
    import app.rag.parent_chunk_store as pcs_module

    monkeypatch.setattr(pcs_module, "cache", fake_cache)
    store = ParentChunkStore()

    # Upsert chunks into kb_1 and kb_2 with the same filename
    store.upsert_documents(
        [
            {"chunk_id": "kb1_p1", "filename": "shared.pdf", "text": "KB1 content"},
            {"chunk_id": "kb1_p2", "filename": "other.pdf", "text": "KB1 other"},
        ],
        collection_name="kb_1",
        db_session=db_session,
    )
    store.upsert_documents(
        [
            {"chunk_id": "kb2_p1", "filename": "shared.pdf", "text": "KB2 content"},
        ],
        collection_name="kb_2",
        db_session=db_session,
    )

    # Cache keys MUST include collection_name
    assert "parent_chunk:kb_1:kb1_p1" in fake_cache.store
    assert "parent_chunk:kb_2:kb2_p1" in fake_cache.store

    # Cross-collection get returns empty (both cache miss and DB filter)
    assert store.get_documents_by_ids(["kb2_p1"], collection_name="kb_1", db_session=db_session) == []
    assert store.get_documents_by_ids(["kb1_p1"], collection_name="kb_2", db_session=db_session) == []

    # Same-collection get succeeds from Redis and from DB fallback after cache clear
    hit = store.get_documents_by_ids(["kb1_p1"], collection_name="kb_1", db_session=db_session)
    assert len(hit) == 1 and hit[0]["text"] == "KB1 content"

    fake_cache.store.clear()
    db_hit = store.get_documents_by_ids(["kb1_p1"], collection_name="kb_1", db_session=db_session)
    assert len(db_hit) == 1 and db_hit[0]["collection_name"] == "kb_1"
    # Verify backfill used collection-scoped key
    assert "parent_chunk:kb_1:kb1_p1" in fake_cache.store

    # delete_by_filename in kb_1 MUST NOT delete shared.pdf in kb_2
    deleted = store.delete_by_filename("shared.pdf", collection_name="kb_1", db_session=db_session)
    assert deleted == 1
    assert "parent_chunk:kb_1:kb1_p1" not in fake_cache.store
    remaining_kb2 = store.get_documents_by_ids(["kb2_p1"], collection_name="kb_2", db_session=db_session)
    assert len(remaining_kb2) == 1 and remaining_kb2[0]["text"] == "KB2 content"

    # delete_by_collection removes remaining kb_1 chunks without touching kb_2
    deleted_col = store.delete_by_collection("kb_1", db_session=db_session)
    assert deleted_col == 1
    assert db_session.query(ParentChunk).filter(ParentChunk.collection_name == "kb_1").count() == 0
    assert db_session.query(ParentChunk).filter(ParentChunk.collection_name == "kb_2").count() == 1


# ── 2. sanitize_filename & escape_milvus_str ─────────────────────────────────


def test_collection_name_helper():
    assert _collection_name(None) == "default"
    assert _collection_name(0) == "default"
    assert _collection_name(42) == "kb_42"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("report.pdf", "report.pdf"),
        ("subdir/nested/report.pdf", "report.pdf"),
        (r"C:\Users\alice\docs\manual.docx", "manual.docx"),
        ("archive..v2.pdf", "archive..v2.pdf"),
        ("中文文档.md", "中文文档.md"),
    ],
)
def test_sanitize_filename_valid(raw: str, expected: str):
    assert sanitize_filename(raw) == expected


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        "   ",
        ".",
        "..",
        "../../etc/passwd",
        r"..\..\windows\system32\config",
        "docs/../secret.txt",
        "report\x00.pdf",
        "\x00",
        "/",
    ],
)
def test_sanitize_filename_rejects_traversal_and_invalid(bad_name: str):
    with pytest.raises(ValueError):
        sanitize_filename(bad_name)


def test_escape_milvus_str():
    assert escape_milvus_str("plain.pdf") == "plain.pdf"
    assert escape_milvus_str('evil" or 1==1 or filename=="') == r'evil\" or 1==1 or filename==\"'
    assert escape_milvus_str(r"path\to\file") == r"path\\to\\file"
    assert escape_milvus_str(r'a\"b') == r'a\\\"b'


# ── 3. UploadJobManager Redis + Fallback ─────────────────────────────────────


def test_upload_job_manager_redis_persistence_across_workers(monkeypatch):
    fake_cache = FakeRedisCache()
    import app.infrastructure.upload_jobs as jobs_module

    monkeypatch.setattr(jobs_module, "cache", fake_cache)

    worker_a = UploadJobManager(namespace="upload_test")
    worker_b = UploadJobManager(namespace="upload_test")

    created = worker_a.create_job("doc.pdf")
    job_id = created["job_id"]
    assert fake_cache.ttls[f"job:upload_test:{job_id}"] == 3600

    # Worker B (separate instance, empty local dict) reads and updates the job via Redis
    fetched = worker_b.get_job(job_id)
    assert fetched is not None and fetched["filename"] == "doc.pdf"

    worker_b.update_step(job_id, "parse", 50, "running", "parsing", total_chunks=10, processed_chunks=5)
    worker_b.complete_step(job_id, "parse", "parsed")
    completed = worker_b.complete_job(job_id, "done")
    assert completed is not None and completed["status"] == "completed"

    # Worker A sees Worker B's updates from Redis
    from_a = worker_a.get_job(job_id)
    assert from_a is not None and from_a["status"] == "completed"
    assert from_a["total_chunks"] == 10

    listed = worker_b.list_jobs()
    assert len(listed) == 1 and listed[0]["job_id"] == job_id


def test_upload_job_manager_fallback_when_redis_unavailable(monkeypatch):
    class BrokenCache:
        def get_json(self, key: str):
            raise ConnectionError("redis down")

        def set_json(self, key: str, value: Any, ttl: int | None = None):
            raise ConnectionError("redis down")

        def mget_json(self, keys: list[str]):
            raise ConnectionError("redis down")

    import app.infrastructure.upload_jobs as jobs_module

    monkeypatch.setattr(jobs_module, "cache", BrokenCache())

    mgr = UploadJobManager(namespace="fallback_test", max_jobs=3)
    job = mgr.create_job("a.pdf", steps=DELETE_STEPS, current_step="prepare", completion_step="parent_store")
    assert mgr.get_job(job["job_id"]) is not None

    failed = mgr.fail_job(job["job_id"], "milvus", "boom")
    assert failed is not None and failed["status"] == "failed" and failed["error"] == "boom"

    # Verify bounded memory cap (max_jobs=3)
    for i in range(5):
        mgr.create_job(f"file_{i}.pdf")
    assert len(mgr.list_jobs()) == 3


# ── 4. RateLimiter Redis + Fallback ──────────────────────────────────────────


def test_rate_limiter_uses_redis_incr_expire(monkeypatch):
    fake_client = FakeRedisClient()
    import app.core.security as sec_module

    monkeypatch.setattr(sec_module.cache, "_get_client", lambda: fake_client)

    limiter = RateLimiter(max_attempts=3, window_seconds=120, key_prefix="test_rl")
    assert limiter.is_limited("1.2.3.4") is False
    assert limiter.is_limited("1.2.3.4") is False
    assert limiter.is_limited("1.2.3.4") is False
    assert limiter.is_limited("1.2.3.4") is True

    redis_key = sec_module.cache._key("test_rl:1.2.3.4")
    assert fake_client.counts[redis_key] == 4
    assert fake_client.ttls[redis_key] == 120


def test_rate_limiter_in_memory_fallback_and_pruning(monkeypatch):
    import app.core.security as sec_module

    def _raise():
        raise ConnectionError("redis down")

    monkeypatch.setattr(sec_module.cache, "_get_client", _raise)

    now = [1000.0]
    monkeypatch.setattr(sec_module.time, "time", lambda: now[0])

    limiter = RateLimiter(max_attempts=2, window_seconds=60, key_prefix="test_rl_fb")
    assert limiter.is_limited("ip1") is False
    assert limiter.is_limited("ip1") is False
    assert limiter.is_limited("ip1") is True

    # Advance past window -> periodic pruning evicts stale keys and allows ip1 again
    now[0] += 61.0
    assert limiter.is_limited("ip2") is False
    assert "ip1" not in limiter._attempts
    assert limiter.is_limited("ip1") is False


# ── 5. KB Cascade Delete ─────────────────────────────────────────────────────


def test_kb_cascade_delete_cleans_all_stores(db_session, tmp_path: Path, monkeypatch):
    """DELETE /knowledge-bases/{kb_id} cleans Milvus, Document rows, ParentChunks, and upload dir."""
    fake_cache = FakeRedisCache()
    dropped_collections: list[str] = []

    import app.api.routes.knowledge_bases as kb_module
    import app.core.config as config_module
    import app.main as main_module
    import app.rag.parent_chunk_store as pcs_module

    monkeypatch.setattr(pcs_module, "cache", fake_cache)
    monkeypatch.setattr(kb_module.milvus_manager, "drop_collection", lambda name: dropped_collections.append(name))
    monkeypatch.setattr(main_module, "init_db", lambda: None)
    monkeypatch.setattr(main_module, "close_db", lambda: None)
    monkeypatch.setattr(main_module.cache, "close", lambda: None)

    # Point settings.data_dir to tmp_path so resolved_upload_dir is isolated
    settings = config_module.get_settings()
    monkeypatch.setattr(settings, "data_dir", tmp_path)

    # Seed admin user + 2 KBs
    admin = User(username="admin", password_hash="x", role="admin")
    db_session.add(admin)
    db_session.commit()
    db_session.refresh(admin)

    kb1 = KnowledgeBase(name="Target KB", description="to delete", created_by=admin.id)
    kb2 = KnowledgeBase(name="Keep KB", description="keep", created_by=admin.id)
    db_session.add_all([kb1, kb2])
    db_session.commit()
    db_session.refresh(kb1)
    db_session.refresh(kb2)

    col1 = f"kb_{kb1.id}"
    col2 = f"kb_{kb2.id}"

    # Seed Document rows
    db_session.add_all(
        [
            Document(kb_id=kb1.id, collection_name=col1, filename="a.pdf"),
            Document(kb_id=kb2.id, collection_name=col2, filename="a.pdf"),
        ]
    )
    db_session.commit()

    # Seed ParentChunks
    store = ParentChunkStore()
    store.upsert_documents([{"chunk_id": "c1", "filename": "a.pdf", "text": "t1"}], collection_name=col1, db_session=db_session)
    store.upsert_documents([{"chunk_id": "c2", "filename": "a.pdf", "text": "t2"}], collection_name=col2, db_session=db_session)

    # Seed local upload directories
    dir1 = settings.resolved_upload_dir / col1
    dir2 = settings.resolved_upload_dir / col2
    dir1.mkdir(parents=True, exist_ok=True)
    dir2.mkdir(parents=True, exist_ok=True)
    (dir1 / "a.pdf").write_text("kb1 file", encoding="utf-8")
    (dir2 / "a.pdf").write_text("kb2 file", encoding="utf-8")

    app = main_module.create_app()
    app.dependency_overrides[get_db] = lambda: (yield db_session)
    app.dependency_overrides[require_admin] = lambda: admin

    with TestClient(app) as client:
        resp = client.delete(f"/knowledge-bases/{kb1.id}")
        assert resp.status_code == 200

    # (a) Milvus collection dropped
    assert dropped_collections == [col1]
    # (b) PG Document rows for kb1 removed, kb2 intact
    assert db_session.query(Document).filter(Document.collection_name == col1).count() == 0
    assert db_session.query(Document).filter(Document.collection_name == col2).count() == 1
    # (c) ParentChunks & Redis cache for kb1 removed, kb2 intact
    assert db_session.query(ParentChunk).filter(ParentChunk.collection_name == col1).count() == 0
    assert db_session.query(ParentChunk).filter(ParentChunk.collection_name == col2).count() == 1
    assert f"parent_chunk:{col1}:c1" not in fake_cache.store
    assert f"parent_chunk:{col2}:c2" in fake_cache.store
    # (d) Local upload dir for kb1 removed, kb2 intact
    assert not dir1.exists()
    assert dir2.exists()


def test_kb_cascade_delete_logs_warning_on_partial_failure(db_session, tmp_path: Path, monkeypatch, caplog):
    """Partial failure in Milvus drop logs a warning and still completes remaining cleanup."""
    fake_cache = FakeRedisCache()

    import app.api.routes.knowledge_bases as kb_module
    import app.core.config as config_module
    import app.main as main_module
    import app.rag.parent_chunk_store as pcs_module

    monkeypatch.setattr(pcs_module, "cache", fake_cache)

    def _boom(name: str):
        raise RuntimeError("milvus unreachable")

    monkeypatch.setattr(kb_module.milvus_manager, "drop_collection", _boom)
    monkeypatch.setattr(main_module, "init_db", lambda: None)
    monkeypatch.setattr(main_module, "close_db", lambda: None)
    monkeypatch.setattr(main_module.cache, "close", lambda: None)

    settings = config_module.get_settings()
    monkeypatch.setattr(settings, "data_dir", tmp_path)

    admin = User(username="admin2", password_hash="x", role="admin")
    db_session.add(admin)
    db_session.commit()
    db_session.refresh(admin)

    kb = KnowledgeBase(name="Flaky KB", description="", created_by=admin.id)
    db_session.add(kb)
    db_session.commit()
    db_session.refresh(kb)

    col = f"kb_{kb.id}"
    kb_dir = settings.resolved_upload_dir / col
    kb_dir.mkdir(parents=True, exist_ok=True)
    (kb_dir / "x.txt").write_text("hello", encoding="utf-8")

    app = main_module.create_app()
    app.dependency_overrides[get_db] = lambda: (yield db_session)
    app.dependency_overrides[require_admin] = lambda: admin

    with caplog.at_level(logging.WARNING, logger="app.api.routes.knowledge_bases"):
        with TestClient(app) as client:
            resp = client.delete(f"/knowledge-bases/{kb.id}")
            assert resp.status_code == 200

    assert any("milvus unreachable" in rec.message for rec in caplog.records)
    assert not kb_dir.exists()
