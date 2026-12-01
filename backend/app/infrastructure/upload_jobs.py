"""上传/删除任务进度管理。

使用 Redis (`cache.set_json` / `cache.get_json`, TTL=3600s) 持久化任务状态，
支持多进程 Worker 共享与自动过期；当 Redis 不可达时自动降级到有界内存存储。
"""

from __future__ import annotations

import logging
import time
from copy import deepcopy
from datetime import UTC, datetime
from threading import Lock
from typing import Literal
from uuid import uuid4

from app.infrastructure.cache import cache

logger = logging.getLogger(__name__)

StepStatus = Literal["pending", "running", "completed", "failed"]
JobStatus = Literal["pending", "running", "completed", "failed"]

JOB_TTL_SECONDS = 3600
MAX_TRACKED_JOBS = 200

DEFAULT_STEPS = [
    ("upload", "文档上传"),
    ("cleanup", "清理旧版本"),
    ("parse", "解析与分块"),
    ("parent_store", "父级分块入库"),
    ("vector_store", "向量化入库"),
]

DELETE_STEPS = [
    ("prepare", "准备删除"),
    ("bm25", "同步 BM25 统计"),
    ("milvus", "删除向量数据"),
    ("parent_store", "删除父级分块"),
]


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


class UploadJobManager:
    """线程安全的上传/删除任务状态容器（Redis 持久化 + 有界内存降级）。"""

    def __init__(
        self,
        namespace: str = "upload",
        *,
        ttl_seconds: int = JOB_TTL_SECONDS,
        max_jobs: int = MAX_TRACKED_JOBS,
    ):
        self._namespace = namespace
        self._ttl = ttl_seconds
        self._max_jobs = max_jobs
        # In-memory fallback: job_id -> (expires_at_monotonic, job_dict)
        self._jobs: dict[str, tuple[float, dict]] = {}
        self._lock = Lock()

    def _job_key(self, job_id: str) -> str:
        return f"job:{self._namespace}:{job_id}"

    def _index_key(self) -> str:
        return f"job:{self._namespace}:index"

    def _prune_local_locked(self, now: float | None = None) -> None:
        current = now if now is not None else time.monotonic()
        expired = [jid for jid, (exp, _) in self._jobs.items() if exp <= current]
        for jid in expired:
            del self._jobs[jid]

        while len(self._jobs) > self._max_jobs:
            oldest_key = next(iter(self._jobs))
            del self._jobs[oldest_key]

    def _save_job_locked(self, job: dict, *, register_in_index: bool = False) -> None:
        job_id = job["job_id"]
        now = time.monotonic()
        self._prune_local_locked(now)
        self._jobs[job_id] = (now + self._ttl, deepcopy(job))
        self._prune_local_locked(now)

        try:
            cache.set_json(self._job_key(job_id), job, ttl=self._ttl)
            if register_in_index:
                raw_index = cache.get_json(self._index_key())
                index = list(raw_index) if isinstance(raw_index, list) else []
                if job_id not in index:
                    index.append(job_id)
                if len(index) > self._max_jobs:
                    index = index[-self._max_jobs :]
                cache.set_json(self._index_key(), index, ttl=self._ttl)
        except Exception as exc:
            logger.warning("Failed to persist job %s to Redis; using local fallback: %s", job_id, exc)

    def _load_job_locked(self, job_id: str) -> dict | None:
        try:
            redis_job = cache.get_json(self._job_key(job_id))
            if isinstance(redis_job, dict):
                now = time.monotonic()
                self._jobs[job_id] = (now + self._ttl, deepcopy(redis_job))
                self._prune_local_locked(now)
                return deepcopy(redis_job)
        except Exception as exc:
            logger.warning("Failed to load job %s from Redis; falling back to local cache: %s", job_id, exc)

        self._prune_local_locked()
        entry = self._jobs.get(job_id)
        if not entry:
            return None
        return deepcopy(entry[1])

    def create_job(
        self,
        filename: str,
        *,
        steps: list[tuple[str, str]] | None = None,
        current_step: str = "upload",
        message: str = "等待上传",
        completion_step: str = "vector_store",
    ) -> dict:
        steps = steps or DEFAULT_STEPS
        job_id = uuid4().hex
        now = _now_iso()
        job = {
            "job_id": job_id,
            "filename": filename,
            "status": "pending",
            "current_step": current_step,
            "message": message,
            # 完成节点用于区分上传和删除，避免 complete_job 写死最后一步。
            "completion_step": completion_step,
            "total_chunks": 0,
            "processed_chunks": 0,
            "error": None,
            "created_at": now,
            "updated_at": now,
            "steps": [
                {
                    "key": key,
                    "label": label,
                    "percent": 0,
                    "status": "pending",
                    "message": "",
                }
                for key, label in steps
            ],
        }
        with self._lock:
            self._save_job_locked(job, register_in_index=True)
            return deepcopy(job)

    def get_job(self, job_id: str) -> dict | None:
        with self._lock:
            return self._load_job_locked(job_id)

    def update_step(
        self,
        job_id: str,
        step_key: str,
        percent: int,
        status: StepStatus = "running",
        message: str = "",
        *,
        total_chunks: int | None = None,
        processed_chunks: int | None = None,
    ) -> dict | None:
        percent = max(0, min(100, int(percent)))
        with self._lock:
            job = self._load_job_locked(job_id)
            if not job:
                return None

            step = self._find_step(job, step_key)
            if not step:
                return None

            step["percent"] = percent
            step["status"] = status
            step["message"] = message
            job["status"] = "failed" if status == "failed" else "running"
            job["current_step"] = step_key
            job["message"] = message
            job["updated_at"] = _now_iso()

            if total_chunks is not None:
                job["total_chunks"] = int(total_chunks)
            if processed_chunks is not None:
                job["processed_chunks"] = int(processed_chunks)

            self._save_job_locked(job)
            return deepcopy(job)

    def complete_step(self, job_id: str, step_key: str, message: str = "") -> dict | None:
        return self.update_step(job_id, step_key, 100, "completed", message)

    def complete_job(self, job_id: str, message: str = "文档入库完成") -> dict | None:
        with self._lock:
            job = self._load_job_locked(job_id)
            if not job:
                return None
            for step in job["steps"]:
                if step["status"] != "failed":
                    step["percent"] = 100
                    step["status"] = "completed"
            job["status"] = "completed"
            job["current_step"] = job.get("completion_step") or job["current_step"]
            job["message"] = message
            job["error"] = None
            job["updated_at"] = _now_iso()
            self._save_job_locked(job)
            return deepcopy(job)

    def fail_job(self, job_id: str, step_key: str, error: str) -> dict | None:
        with self._lock:
            job = self._load_job_locked(job_id)
            if not job:
                return None
            step = self._find_step(job, step_key)
            if step:
                step["status"] = "failed"
                step["message"] = error
            job["status"] = "failed"
            job["current_step"] = step_key
            job["message"] = error
            job["error"] = error
            job["updated_at"] = _now_iso()
            self._save_job_locked(job)
            return deepcopy(job)

    def list_jobs(self) -> list[dict]:
        with self._lock:
            redis_jobs: list[dict] = []
            try:
                raw_index = cache.get_json(self._index_key())
                if isinstance(raw_index, list) and raw_index:
                    keys = [self._job_key(jid) for jid in raw_index]
                    if hasattr(cache, "mget_json"):
                        fetched = cache.mget_json(keys)
                        for key in keys:
                            job = fetched.get(key)
                            if isinstance(job, dict):
                                redis_jobs.append(deepcopy(job))
                    else:
                        for key in keys:
                            job = cache.get_json(key)
                            if isinstance(job, dict):
                                redis_jobs.append(deepcopy(job))
            except Exception as exc:
                logger.warning("Failed to list jobs from Redis; falling back to local cache: %s", exc)

            if redis_jobs:
                return redis_jobs

            self._prune_local_locked()
            return [deepcopy(job) for _, job in self._jobs.values()]

    @staticmethod
    def _find_step(job: dict, step_key: str) -> dict | None:
        for step in job["steps"]:
            if step["key"] == step_key:
                return step
        return None


upload_job_manager = UploadJobManager(namespace="upload")
delete_job_manager = UploadJobManager(namespace="delete")
