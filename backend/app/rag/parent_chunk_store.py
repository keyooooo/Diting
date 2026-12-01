"""父级分块文档存储（用于 Auto-merging Retriever）"""

import logging
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from app.core.database import SessionLocal
from app.infrastructure.cache import cache
from app.models import ParentChunk

logger = logging.getLogger(__name__)


class ParentChunkStore:
    """基于 PostgreSQL + Redis 的父级分块存储（按 collection_name 隔离）。"""

    @staticmethod
    def _to_dict(item: ParentChunk) -> dict:
        return {
            "text": item.text,
            "filename": item.filename,
            "file_type": item.file_type,
            "file_path": item.file_path,
            "page_number": item.page_number,
            "chunk_id": item.chunk_id,
            "collection_name": item.collection_name,
            "parent_chunk_id": item.parent_chunk_id,
            "root_chunk_id": item.root_chunk_id,
            "chunk_level": item.chunk_level,
            "chunk_idx": item.chunk_idx,
        }

    @staticmethod
    def _cache_key(chunk_id: str, collection_name: str = "default") -> str:
        return f"parent_chunk:{collection_name}:{chunk_id}"

    @staticmethod
    def _build_upsert_stmt(db, insert_payloads: list[dict[str, Any]]):
        bind = db.get_bind()
        dialect_name = bind.dialect.name if bind is not None else "postgresql"
        insert_fn = sqlite_insert if dialect_name == "sqlite" else pg_insert
        stmt = insert_fn(ParentChunk).values(insert_payloads)
        update_columns = {
            col.name: stmt.excluded[col.name]
            for col in ParentChunk.__table__.columns
            if col.name not in ["id", "chunk_id", "created_at"]
        }
        return stmt.on_conflict_do_update(
            index_elements=["chunk_id"],
            set_=update_columns,
        )

    def upsert_documents(
        self,
        docs: list[dict[str, Any]],
        collection_name: str = "default",
        db_session=None,
    ) -> int:
        """高性能批量写入/更新（原生支持 ON CONFLICT 事务 + 缓存原子同步）。"""
        if not docs:
            return 0

        db = db_session or SessionLocal()
        current_time = datetime.now(UTC)

        insert_payloads = []
        cache_mapping = {}

        for doc in docs:
            chunk_id = (doc.get("chunk_id") or "").strip()
            if not chunk_id:
                continue

            base_data = {
                "collection_name": collection_name,
                "text": doc.get("text", ""),
                "filename": doc.get("filename", ""),
                "file_type": doc.get("file_type", ""),
                "file_path": doc.get("file_path", ""),
                "page_number": int(doc.get("page_number", 0) or 0),
                "parent_chunk_id": doc.get("parent_chunk_id", ""),
                "root_chunk_id": doc.get("root_chunk_id", ""),
                "chunk_level": int(doc.get("chunk_level", 0) or 0),
                "chunk_idx": int(doc.get("chunk_idx", 0) or 0),
            }

            insert_payloads.append(
                {
                    "chunk_id": chunk_id,
                    **base_data,
                    "updated_at": current_time,
                }
            )
            cache_mapping[self._cache_key(chunk_id, collection_name)] = {
                "chunk_id": chunk_id,
                **base_data,
            }

        if not insert_payloads:
            return 0

        try:
            upsert_stmt = self._build_upsert_stmt(db, insert_payloads)
            db.execute(upsert_stmt)
            db.commit()

            if hasattr(cache, "mset_json"):
                cache.mset_json(cache_mapping)
            else:
                with cache.pipeline() as pipe:
                    for k, v in cache_mapping.items():
                        pipe.set_json(k, v)
                    pipe.execute()

            return len(insert_payloads)
        except Exception as e:
            db.rollback()
            logger.error("批量 Upsert 失败，事务已回滚。错误原因: %s", e)
            raise
        finally:
            if not db_session:
                db.close()

    def get_documents_by_ids(
        self,
        chunk_ids: list[str],
        collection_name: str = "default",
        db_session=None,
    ) -> list[dict]:
        """批量查询父块：Redis 缓存 → 数据库兜底 → 缓存回填 → 按原始顺序返回。"""
        if not chunk_ids:
            return []

        cache_key_to_id: dict[str, str] = {}
        clean_ids: list[str] = []
        for cid in chunk_ids:
            raw_id = (cid or "").strip()
            if not raw_id:
                continue
            clean_ids.append(raw_id)
            cache_key_to_id[self._cache_key(raw_id, collection_name)] = raw_id

        if not clean_ids:
            return []

        ordered_results: dict[str, dict] = {}
        missing_ids: list[str] = []

        cached_map = cache.mget_json(list(cache_key_to_id.keys()))
        for cache_key, raw_id in cache_key_to_id.items():
            if cache_key in cached_map:
                ordered_results[raw_id] = cached_map[cache_key]
            else:
                missing_ids.append(raw_id)

        if missing_ids:
            db = db_session or SessionLocal()
            try:
                rows = (
                    db.query(ParentChunk)
                    .filter(
                        ParentChunk.collection_name == collection_name,
                        ParentChunk.chunk_id.in_(missing_ids),
                    )
                    .all()
                )
                backfill_payload: dict[str, dict] = {}
                for row in rows:
                    data = self._to_dict(row)
                    ordered_results[row.chunk_id] = data
                    backfill_payload[self._cache_key(row.chunk_id, collection_name)] = data

                if backfill_payload:
                    cache.mset_json(backfill_payload)
            finally:
                if not db_session:
                    db.close()

        return [ordered_results[cid] for cid in clean_ids if cid in ordered_results]

    def delete_by_filename(
        self,
        filename: str,
        collection_name: str = "default",
        db_session=None,
    ) -> int:
        """按集合与文件名删除父级分块，返回删除条数。"""
        if not filename:
            return 0

        db = db_session or SessionLocal()
        try:
            rows = (
                db.query(ParentChunk.chunk_id)
                .filter(
                    ParentChunk.filename == filename,
                    ParentChunk.collection_name == collection_name,
                )
                .all()
            )
            chunk_ids = [row.chunk_id for row in rows]
            deleted_count = len(chunk_ids)

            if deleted_count > 0:
                for cid in chunk_ids:
                    cache.delete(self._cache_key(cid, collection_name))

                (
                    db.query(ParentChunk)
                    .filter(
                        ParentChunk.filename == filename,
                        ParentChunk.collection_name == collection_name,
                    )
                    .delete(synchronize_session=False)
                )
                db.commit()

            return deleted_count
        except Exception as e:
            db.rollback()
            logger.error("删除集合 %s 中文件 %s 的父块数据失败: %s", collection_name, filename, e)
            raise
        finally:
            if not db_session:
                db.close()

    def delete_by_collection(
        self,
        collection_name: str,
        db_session=None,
    ) -> int:
        """按集合删除全部父级分块（PostgreSQL + Redis 缓存），返回删除条数。"""
        if not collection_name:
            return 0

        db = db_session or SessionLocal()
        try:
            rows = (
                db.query(ParentChunk.chunk_id)
                .filter(ParentChunk.collection_name == collection_name)
                .all()
            )
            chunk_ids = [row.chunk_id for row in rows]
            deleted_count = len(chunk_ids)

            if deleted_count > 0:
                for cid in chunk_ids:
                    cache.delete(self._cache_key(cid, collection_name))

                (
                    db.query(ParentChunk)
                    .filter(ParentChunk.collection_name == collection_name)
                    .delete(synchronize_session=False)
                )
                db.commit()

            return deleted_count
        except Exception as e:
            db.rollback()
            logger.error("删除集合 %s 的父块数据失败: %s", collection_name, e)
            raise
        finally:
            if not db_session:
                db.close()
