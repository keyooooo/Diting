"""文档向量化并写入 Milvus（密集向量本地计算，稀疏向量由 Milvus 2.5 原生 BM25 Function 自动生成）。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from app.rag.embedding import get_embedding_service
from app.rag.milvus_client import MilvusManager


class MilvusWriter:
    """文档向量化并写入 Milvus 服务。"""

    def __init__(self, milvus_manager: MilvusManager | None = None):
        self.milvus_manager = milvus_manager or MilvusManager()

    def write_documents(
        self,
        documents: list[dict[str, Any]],
        batch_size: int = 50,
        progress_callback: Callable[[int, int], None] | None = None,
        *,
        collection_name: str,
    ) -> None:
        """批量写入文档到 Milvus（不传 sparse_embedding，由 Milvus 2.5 BM25 Function 自动计算）。"""
        if not documents:
            return

        self.milvus_manager.init_collection(collection_name)
        embedding_service = get_embedding_service(collection_name)

        total = len(documents)
        for i in range(0, total, batch_size):
            batch = documents[i : i + batch_size]
            texts = [doc["text"] for doc in batch]
            dense_embeddings = embedding_service.get_embeddings(texts)

            insert_data = [
                {
                    "dense_embedding": dense_emb,
                    "text": doc["text"],
                    "filename": doc["filename"],
                    "file_type": doc["file_type"],
                    "file_path": doc.get("file_path", ""),
                    "page_number": doc.get("page_number", 0),
                    "chunk_idx": doc.get("chunk_idx", 0),
                    "chunk_id": doc.get("chunk_id", ""),
                    "parent_chunk_id": doc.get("parent_chunk_id", ""),
                    "root_chunk_id": doc.get("root_chunk_id", ""),
                    "chunk_level": doc.get("chunk_level", 0),
                }
                for doc, dense_emb in zip(batch, dense_embeddings, strict=True)
            ]

            self.milvus_manager.insert(collection_name, insert_data)

            if progress_callback:
                processed = min(i + batch_size, total)
                progress_callback(processed, total)
