"""文本密集向量化服务（进程级线程安全 BGE-M3 单例，稀疏检索已迁移至 Milvus 2.5 原生 BM25）。"""

from __future__ import annotations

import threading
from typing import Any

from langchain_huggingface import HuggingFaceEmbeddings

from app.core.config import get_settings

_dense_embedder: Any | None = None
_dense_embedder_lock = threading.Lock()

_embedding_service: EmbeddingService | None = None
_service_lock = threading.Lock()


def _create_dense_embedder() -> HuggingFaceEmbeddings:
    settings = get_settings()
    settings.configure_model_cache_env()
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        cache_folder=str(settings.resolved_hf_home),
        model_kwargs={"device": settings.embedding_device},
        encode_kwargs={"normalize_embeddings": True},
    )


def _get_dense_embedder() -> Any:
    """返回进程级唯一的密集向量模型实例（double-checked locking）。"""
    global _dense_embedder
    if _dense_embedder is None:
        with _dense_embedder_lock:
            if _dense_embedder is None:
                _dense_embedder = _create_dense_embedder()
    return _dense_embedder


class EmbeddingService:
    """密集向量化服务（共享进程级 BGE-M3 单例）。"""

    def __init__(self, embedder: Any | None = None):
        self._embedder = embedder if embedder is not None else _get_dense_embedder()

    def get_embeddings(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            return self._embedder.embed_documents(texts)
        except Exception as e:
            raise RuntimeError(f"本地嵌入模型调用失败: {e}") from e

    def get_query_embedding(self, query: str) -> list[float]:
        if not query:
            return []
        try:
            return self._embedder.embed_query(query)
        except Exception as e:
            raise RuntimeError(f"本地嵌入模型查询向量化失败: {e}") from e


def get_embedding_service(collection_name: str | None = None) -> EmbeddingService:
    """获取进程级共享的 EmbeddingService 单例。

    `collection_name` 保留用于向后兼容；BM25 已迁移至 Milvus 2.5 原生 Function，
    所有知识库共享同一个 BGE-M3 模型权重，避免多知识库重复加载内存爆炸。
    """
    _ = collection_name
    global _embedding_service
    if _embedding_service is None:
        with _service_lock:
            if _embedding_service is None:
                _embedding_service = EmbeddingService()
    return _embedding_service
