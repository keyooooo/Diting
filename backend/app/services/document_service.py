"""文档管理服务：统一编排文档上传、解析分块、入库、列表查询与删除。"""

from __future__ import annotations

import inspect
import logging
from pathlib import Path
from typing import Any

from fastapi import UploadFile

from app.core.config import get_settings
from app.infrastructure.upload_jobs import (
    DELETE_STEPS,
    UploadJobManager,
    delete_job_manager,
    upload_job_manager,
)
from app.rag.document_loader import DocumentLoader
from app.rag.milvus_client import MilvusManager
from app.rag.milvus_writer import MilvusWriter
from app.rag.parent_chunk_store import ParentChunkStore

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".docx", ".doc", ".xlsx", ".xls", ".md")


def sanitize_filename(filename: str) -> str:
    """清洗并校验上传/删除文件名，拒绝空值、空字节与路径遍历。"""
    if not filename or not filename.strip():
        raise ValueError("文件名不能为空")
    if "\x00" in filename:
        raise ValueError("非法文件名：包含空字节")

    normalized = filename.replace("\\", "/")
    parts = [part for part in normalized.split("/") if part]
    if any(part == ".." for part in parts):
        raise ValueError("非法文件名：禁止路径遍历")

    safe_name = Path(normalized).name.strip()
    if not safe_name or safe_name in {".", ".."} or "/" in safe_name or "\\" in safe_name:
        raise ValueError("文件名不合法")
    return safe_name


def escape_milvus_str(value: str) -> str:
    """转义 Milvus filter 表达式中的反斜杠与双引号，防止表达式注入。"""
    return value.replace("\\", "\\\\").replace('"', '\\"')


def is_supported_document(filename: str) -> bool:
    """判断文件名是否为支持的文档格式。"""
    return filename.lower().endswith(SUPPORTED_EXTENSIONS)


class DocumentService:
    """封装文档生命周期操作（上传、异步入库、列表、删除），与 HTTP 路由解耦。"""

    def __init__(
        self,
        *,
        loader: DocumentLoader | None = None,
        parent_chunk_store: ParentChunkStore | None = None,
        milvus_manager: MilvusManager | None = None,
        milvus_writer: MilvusWriter | None = None,
        upload_jobs: UploadJobManager | None = None,
        delete_jobs: UploadJobManager | None = None,
    ):
        self.loader = loader or DocumentLoader()
        self.parent_chunk_store = parent_chunk_store or ParentChunkStore()
        self.milvus_manager = milvus_manager or MilvusManager()
        self.milvus_writer = milvus_writer or MilvusWriter(milvus_manager=self.milvus_manager)
        self.upload_jobs = upload_jobs or upload_job_manager
        self.delete_jobs = delete_jobs or delete_job_manager

    @staticmethod
    def build_filename_filter(filename: str) -> str:
        safe_name = sanitize_filename(filename)
        return f'filename == "{escape_milvus_str(safe_name)}"'

    def resolve_upload_path(self, filename: str, *, collection_name: str) -> tuple[str, Path]:
        """校验文件名并解析出按 collection 隔离的安全落盘路径。"""
        safe_name = sanitize_filename(filename)
        collection_dir = (get_settings().resolved_upload_dir / collection_name).resolve()
        collection_dir.mkdir(parents=True, exist_ok=True)
        target_path = (collection_dir / safe_name).resolve()
        if target_path.parent != collection_dir:
            raise ValueError("非法文件名：目标路径超出上传目录")
        return safe_name, target_path

    async def save_upload_file(self, file: UploadFile, file_path: Path) -> None:
        """按 1MB 分块流式写入上传文件，避免大文件一次性占满内存。"""
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "wb") as f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)

    def _upsert_parent_chunks(self, parent_docs: list[dict[str, Any]], collection_name: str) -> int:
        fn = self.parent_chunk_store.upsert_documents
        if "collection_name" in inspect.signature(fn).parameters:
            return fn(parent_docs, collection_name=collection_name)
        return fn(parent_docs)

    def _delete_parent_chunks(self, filename: str, collection_name: str) -> int:
        fn = self.parent_chunk_store.delete_by_filename
        if "collection_name" in inspect.signature(fn).parameters:
            return fn(filename, collection_name=collection_name)
        return fn(filename)

    def _cleanup_existing_document(self, filename: str, *, collection_name: str) -> None:
        self.milvus_manager.init_collection(collection_name)
        delete_expr = self.build_filename_filter(filename)
        try:
            self.milvus_manager.delete(collection_name, delete_expr)
        except Exception as exc:
            logger.warning("清理旧 Milvus 数据失败 (collection=%s, filename=%s): %s", collection_name, filename, exc)
        try:
            self._delete_parent_chunks(filename, collection_name)
        except Exception as exc:
            logger.warning("清理旧父级分块失败 (collection=%s, filename=%s): %s", collection_name, filename, exc)

    def list_documents(self, *, collection_name: str) -> list[dict[str, Any]]:
        """列出指定 collection 中的所有文档及叶子分块统计。"""
        self.milvus_manager.init_collection(collection_name)
        results = self.milvus_manager.query(
            collection_name,
            output_fields=["filename", "file_type"],
            limit=10000,
        )

        file_stats: dict[str, dict[str, Any]] = {}
        for item in results:
            filename = item.get("filename", "")
            file_type = item.get("file_type", "")
            if filename not in file_stats:
                file_stats[filename] = {
                    "filename": filename,
                    "file_type": file_type,
                    "chunk_count": 0,
                }
            file_stats[filename]["chunk_count"] += 1

        return list(file_stats.values())

    def ingest_file_sync(
        self,
        file_path: str | Path,
        filename: str,
        *,
        collection_name: str,
    ) -> dict[str, Any]:
        """同步执行旧版清理、文档解析三级分块、父块入库与 Milvus 向量化写入。"""
        safe_name = sanitize_filename(filename)
        self._cleanup_existing_document(safe_name, collection_name=collection_name)

        new_docs = self.loader.load_document(
            file_path,
            filename=safe_name,
            collection_name=collection_name,
        )
        if not new_docs:
            raise ValueError("文档处理失败，未能提取内容")

        parent_docs = [doc for doc in new_docs if int(doc.get("chunk_level", 0) or 0) in (1, 2)]
        leaf_docs = [doc for doc in new_docs if int(doc.get("chunk_level", 0) or 0) == 3]
        if not leaf_docs:
            raise ValueError("文档处理失败，未生成可检索叶子分块")

        self._upsert_parent_chunks(parent_docs, collection_name)
        self.milvus_writer.write_documents(leaf_docs, collection_name=collection_name)

        return {
            "filename": safe_name,
            "leaf_count": len(leaf_docs),
            "parent_count": len(parent_docs),
        }

    def process_upload_job(
        self,
        job_id: str,
        file_path: str,
        filename: str,
        *,
        collection_name: str,
    ) -> None:
        """后台异步上传编排：执行清理、解析分块、父块入库、向量化入库并更新进度。"""
        failed_step = "cleanup"
        try:
            safe_name = sanitize_filename(filename)
            self.upload_jobs.complete_step(job_id, "upload", "文件已保存到服务器")

            failed_step = "cleanup"
            self.upload_jobs.update_step(job_id, "cleanup", 10, "running", "正在清理同名旧文档")
            self._cleanup_existing_document(safe_name, collection_name=collection_name)
            self.upload_jobs.complete_step(job_id, "cleanup", "旧版本清理完成")

            failed_step = "parse"
            self.upload_jobs.update_step(job_id, "parse", 5, "running", "正在解析文档并执行三级分块")
            new_docs = self.loader.load_document(
                file_path,
                filename=safe_name,
                collection_name=collection_name,
            )
            if not new_docs:
                raise ValueError("文档处理失败，未能提取内容")

            parent_docs = [doc for doc in new_docs if int(doc.get("chunk_level", 0) or 0) in (1, 2)]
            leaf_docs = [doc for doc in new_docs if int(doc.get("chunk_level", 0) or 0) == 3]
            if not leaf_docs:
                raise ValueError("文档处理失败，未生成可检索叶子分块")
            self.upload_jobs.complete_step(
                job_id,
                "parse",
                f"解析完成：父级分块 {len(parent_docs)} 个，叶子分块 {len(leaf_docs)} 个",
            )

            failed_step = "parent_store"
            self.upload_jobs.update_step(job_id, "parent_store", 20, "running", "正在写入父级分块")
            self._upsert_parent_chunks(parent_docs, collection_name)
            self.upload_jobs.complete_step(
                job_id, "parent_store", f"父级分块已入库：{len(parent_docs)} 个"
            )

            failed_step = "vector_store"
            total_leaf = len(leaf_docs)
            self.upload_jobs.update_step(
                job_id,
                "vector_store",
                0,
                "running",
                f"正在向量化入库：0 / {total_leaf}",
                total_chunks=total_leaf,
                processed_chunks=0,
            )

            def _on_vector_progress(processed: int, total: int) -> None:
                percent = round(processed * 100 / total) if total else 100
                self.upload_jobs.update_step(
                    job_id,
                    "vector_store",
                    percent,
                    "running",
                    f"正在向量化入库：{processed} / {total}",
                    total_chunks=total,
                    processed_chunks=processed,
                )

            self.milvus_writer.write_documents(
                leaf_docs,
                progress_callback=_on_vector_progress,
                collection_name=collection_name,
            )
            self.upload_jobs.complete_step(
                job_id, "vector_store", f"向量化入库完成：{total_leaf} 个叶子分块"
            )
            self.upload_jobs.complete_job(job_id, f"成功上传并处理 {safe_name}")
        except Exception as e:
            self.upload_jobs.fail_job(job_id, failed_step, str(e))

    def delete_document_sync(self, filename: str, *, collection_name: str) -> dict[str, Any]:
        """同步删除文档在 Milvus 中的向量以及父级分块。"""
        safe_name = sanitize_filename(filename)
        self.milvus_manager.init_collection(collection_name)
        delete_expr = self.build_filename_filter(safe_name)
        result = self.milvus_manager.delete(collection_name, delete_expr)
        deleted_count = result.get("delete_count", 0) if isinstance(result, dict) else 0
        self._delete_parent_chunks(safe_name, collection_name)
        return {
            "filename": safe_name,
            "chunks_deleted": deleted_count,
        }

    def create_delete_job(self, filename: str) -> dict[str, Any]:
        safe_name = sanitize_filename(filename)
        job = self.delete_jobs.create_job(
            safe_name,
            steps=DELETE_STEPS,
            current_step="prepare",
            message="等待删除",
            completion_step="parent_store",
        )
        self.delete_jobs.update_step(job["job_id"], "prepare", 1, "running", "删除任务已提交")
        return job

    def process_delete_job(
        self,
        job_id: str,
        filename: str,
        *,
        collection_name: str,
    ) -> None:
        """后台异步删除文档，并更新每个阶段进度。"""
        failed_step = "prepare"
        try:
            safe_name = sanitize_filename(filename)
            failed_step = "prepare"
            self.delete_jobs.update_step(job_id, "prepare", 20, "running", "正在初始化 Milvus 集合")
            self.milvus_manager.init_collection(collection_name)
            delete_expr = self.build_filename_filter(safe_name)
            self.delete_jobs.complete_step(job_id, "prepare", "删除任务已创建")

            # Milvus 2.5 原生 BM25 自动维护词频统计，不再需要本地 bm25_*.json 同步
            self.delete_jobs.complete_step(job_id, "bm25", "Milvus 原生 BM25 自动同步")

            failed_step = "milvus"
            self.delete_jobs.update_step(job_id, "milvus", 30, "running", "正在删除 Milvus 向量数据")
            result = self.milvus_manager.delete(collection_name, delete_expr)
            deleted_count = result.get("delete_count", 0) if isinstance(result, dict) else 0
            self.delete_jobs.complete_step(job_id, "milvus", f"向量数据已删除：{deleted_count} 条")

            failed_step = "parent_store"
            self.delete_jobs.update_step(
                job_id, "parent_store", 30, "running", "正在删除 Redis/PostgreSQL 父级分块"
            )
            self._delete_parent_chunks(safe_name, collection_name)
            self.delete_jobs.complete_step(job_id, "parent_store", "父级分块已删除")

            self.delete_jobs.complete_job(
                job_id, f"已删除 {safe_name}，向量数据 {deleted_count} 条"
            )
        except Exception as e:
            self.delete_jobs.fail_job(job_id, failed_step, str(e))


document_service = DocumentService()
