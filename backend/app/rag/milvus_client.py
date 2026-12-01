"""Milvus 2.5 客户端 - 支持密集向量 + 原生 BM25 稀疏向量混合检索"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any, TypeVar

from pymilvus import AnnSearchRequest, DataType, Function, FunctionType, MilvusClient, RRFRanker
from pymilvus.exceptions import MilvusException

from app.core.config import get_settings

# Milvus 单次 query 的 limit 上限（超出会报 invalid max query result window）
QUERY_MAX_LIMIT = 16384
T = TypeVar("T")

_RETRIEVE_OUTPUT_FIELDS = [
    "text",
    "filename",
    "file_type",
    "page_number",
    "chunk_id",
    "parent_chunk_id",
    "root_chunk_id",
    "chunk_level",
    "chunk_idx",
]


def _escape_milvus_str(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _extract_hit_fields(hit: dict[str, Any]) -> dict[str, Any]:
    entity = hit.get("entity")
    source = entity if isinstance(entity, dict) else hit
    return {
        "id": hit.get("id"),
        "text": source.get("text", ""),
        "filename": source.get("filename", ""),
        "file_type": source.get("file_type", ""),
        "page_number": source.get("page_number", 0),
        "chunk_id": source.get("chunk_id", ""),
        "parent_chunk_id": source.get("parent_chunk_id", ""),
        "root_chunk_id": source.get("root_chunk_id", ""),
        "chunk_level": source.get("chunk_level", 0),
        "chunk_idx": source.get("chunk_idx", 0),
        "score": hit.get("distance", 0.0),
    }


class MilvusManager:
    """Milvus 连接和集合管理 - 支持 Milvus 2.5 原生 BM25 混合检索。"""

    def __init__(self, host: str | None = None, port: int | str | None = None):
        settings = get_settings()
        self.host = host or settings.milvus_host
        self.port = int(port) if port is not None else settings.milvus_port
        self.uri = f"http://{self.host}:{self.port}"
        # 延迟连接：避免 Milvus 不可用时 import 阶段即报错
        self.client: MilvusClient | None = None
        self._client_lock = threading.RLock()

    def _get_client(self) -> MilvusClient:
        with self._client_lock:
            if self.client is None:
                self.client = MilvusClient(uri=self.uri)
            return self.client

    @staticmethod
    def _is_closed_channel_error(exc: Exception) -> bool:
        if isinstance(exc, (ValueError, MilvusException)) and "closed channel" in str(exc).lower():
            return True
        return False

    @staticmethod
    def _close_client(client: Any) -> None:
        close = getattr(client, "close", None)
        if not callable(close):
            return
        try:
            close()
        except Exception:
            pass

    def _reset_client(self, failed_client: Any = None) -> None:
        with self._client_lock:
            if self.client is None:
                return
            if failed_client is not None and self.client is not failed_client:
                return
            client = self.client
            self.client = None

        self._close_client(client)

    def _run_with_reconnect(self, operation: Callable[[MilvusClient], T]) -> T:
        client = self._get_client()
        try:
            return operation(client)
        except Exception as exc:
            if not self._is_closed_channel_error(exc):
                raise

            self._reset_client(client)
            return operation(self._get_client())

    def init_collection(self, collection_name: str, dense_dim: int | None = None) -> None:
        """初始化 Milvus 2.5 集合，配置密集向量 + 原生 BM25 Function 稀疏向量。"""
        if dense_dim is None:
            dense_dim = get_settings().dense_embedding_dim

        def _init(client: MilvusClient) -> None:
            if client.has_collection(collection_name):
                return

            schema = client.create_schema(auto_id=True, enable_dynamic_field=True)

            # 主键
            schema.add_field("id", DataType.INT64, is_primary=True, auto_id=True)

            # 密集向量（来自 BGE-M3 等模型）
            schema.add_field("dense_embedding", DataType.FLOAT_VECTOR, dim=dense_dim)

            # 稀疏向量（由 Milvus 2.5 原生 BM25 Function 自动从 text 生成）
            schema.add_field("sparse_embedding", DataType.SPARSE_FLOAT_VECTOR)

            # 文本字段开启中文分词器，供 BM25 Function 使用
            schema.add_field(
                "text",
                DataType.VARCHAR,
                max_length=65535,
                enable_analyzer=True,
                analyzer_params={"type": "chinese"},
            )
            schema.add_field("filename", DataType.VARCHAR, max_length=255)
            schema.add_field("file_type", DataType.VARCHAR, max_length=50)
            schema.add_field("file_path", DataType.VARCHAR, max_length=1024)
            schema.add_field("page_number", DataType.INT64)
            schema.add_field("chunk_idx", DataType.INT64)

            # Auto-merging 所需层级字段
            schema.add_field("chunk_id", DataType.VARCHAR, max_length=512)
            schema.add_field("parent_chunk_id", DataType.VARCHAR, max_length=512)
            schema.add_field("root_chunk_id", DataType.VARCHAR, max_length=512)
            schema.add_field("chunk_level", DataType.INT64)

            # Milvus 2.5 原生 BM25 Function：text -> sparse_embedding
            bm25_function = Function(
                name="text_bm25_emb",
                function_type=FunctionType.BM25,
                input_field_names=["text"],
                output_field_names=["sparse_embedding"],
            )
            schema.add_function(bm25_function)

            index_params = client.prepare_index_params()
            index_params.add_index(
                field_name="dense_embedding",
                index_type="HNSW",
                metric_type="IP",
                params={"M": 16, "efConstruction": 256},
            )
            index_params.add_index(
                field_name="sparse_embedding",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="BM25",
            )

            client.create_collection(
                collection_name=collection_name,
                schema=schema,
                index_params=index_params,
            )

        self._run_with_reconnect(_init)

    def insert(self, collection_name: str, data: list[dict[str, Any]]):
        """插入数据到 Milvus。"""
        return self._run_with_reconnect(lambda client: client.insert(collection_name, data))

    def query(
        self,
        collection_name: str,
        filter_expr: str = "",
        output_fields: list[str] | None = None,
        limit: int = 10000,
        offset: int = 0,
    ):
        """查询数据。limit 不宜超过 QUERY_MAX_LIMIT。"""
        return self._run_with_reconnect(
            lambda client: client.query(
                collection_name=collection_name,
                filter=filter_expr,
                output_fields=output_fields or ["filename", "file_type"],
                limit=min(limit, QUERY_MAX_LIMIT),
                offset=offset,
            )
        )

    def query_all(
        self,
        collection_name: str,
        filter_expr: str = "",
        output_fields: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """分页拉取匹配 filter 的全部行，避免单次 limit 超过服务端窗口。"""
        fields = output_fields or ["filename", "file_type"]
        out: list[dict[str, Any]] = []
        offset = 0
        while True:
            batch = self._run_with_reconnect(
                lambda client, _offset=offset: client.query(
                    collection_name=collection_name,
                    filter=filter_expr,
                    output_fields=fields,
                    limit=QUERY_MAX_LIMIT,
                    offset=_offset,
                )
            )
            if not batch:
                break
            out.extend(batch)
            if len(batch) < QUERY_MAX_LIMIT:
                break
            offset += len(batch)
        return out

    def get_chunks_by_ids(self, collection_name: str, chunk_ids: list[str]) -> list[dict[str, Any]]:
        """根据 chunk_id 批量查询分块。"""
        ids = [item for item in chunk_ids if item]
        if not ids:
            return []
        quoted_ids = ", ".join(f'"{_escape_milvus_str(item)}"' for item in ids)
        filter_expr = f"chunk_id in [{quoted_ids}]"
        return self.query(
            collection_name=collection_name,
            filter_expr=filter_expr,
            output_fields=_RETRIEVE_OUTPUT_FIELDS,
            limit=len(ids),
        )

    def hybrid_retrieve(
        self,
        collection_name: str,
        dense_embedding: list[float],
        query_text: str,
        top_k: int = 5,
        rrf_k: int = 60,
        filter_expr: str = "",
    ) -> list[dict[str, Any]]:
        """混合检索 - 使用 RRF 融合密集向量和 Milvus 2.5 原生 BM25 稀疏检索结果。"""
        dense_search = AnnSearchRequest(
            data=[dense_embedding],
            anns_field="dense_embedding",
            param={"metric_type": "IP", "params": {"ef": 64}},
            limit=top_k * 2,
            expr=filter_expr,
        )

        sparse_search = AnnSearchRequest(
            data=[query_text],
            anns_field="sparse_embedding",
            param={"metric_type": "BM25"},
            limit=top_k * 2,
            expr=filter_expr,
        )

        reranker = RRFRanker(k=rrf_k)

        results = self._run_with_reconnect(
            lambda client: client.hybrid_search(
                collection_name=collection_name,
                reqs=[dense_search, sparse_search],
                ranker=reranker,
                limit=top_k,
                output_fields=_RETRIEVE_OUTPUT_FIELDS,
            )
        )

        formatted_results: list[dict[str, Any]] = []
        for hits in results:
            for hit in hits:
                formatted_results.append(_extract_hit_fields(hit))
        return formatted_results

    def dense_retrieve(
        self,
        collection_name: str,
        dense_embedding: list[float],
        top_k: int = 5,
        filter_expr: str = "",
    ) -> list[dict[str, Any]]:
        """仅使用密集向量检索（降级模式，用于稀疏检索不可用时）。"""
        results = self._run_with_reconnect(
            lambda client: client.search(
                collection_name=collection_name,
                data=[dense_embedding],
                anns_field="dense_embedding",
                search_params={"metric_type": "IP", "params": {"ef": 64}},
                limit=top_k,
                output_fields=_RETRIEVE_OUTPUT_FIELDS,
                filter=filter_expr,
            )
        )

        formatted_results: list[dict[str, Any]] = []
        for hits in results:
            for hit in hits:
                formatted_results.append(_extract_hit_fields(hit))
        return formatted_results

    def delete(self, collection_name: str, filter_expr: str):
        """删除数据。"""
        return self._run_with_reconnect(
            lambda client: client.delete(
                collection_name=collection_name,
                filter=filter_expr,
            )
        )

    def has_collection(self, collection_name: str) -> bool:
        """检查集合是否存在。"""
        return self._run_with_reconnect(lambda client: client.has_collection(collection_name))

    def drop_collection(self, collection_name: str) -> None:
        """删除集合（用于重建 schema 或清理知识库）。"""

        def _drop(client: MilvusClient) -> None:
            if client.has_collection(collection_name):
                client.drop_collection(collection_name)

        self._run_with_reconnect(_drop)
