"""Hermetic unit tests for Spec 3: RAG Write & Retrieval Engine Rewrite."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from langchain_community.document_loaders import UnstructuredExcelLoader
from pymilvus import DataType, FunctionType

from app.core.config import get_settings
from app.infrastructure.upload_jobs import UploadJobManager
from app.rag import embedding as embedding_module
from app.rag import retrieval as retrieval_module
from app.rag.document_loader import DocumentLoader
from app.rag.milvus_client import MilvusManager
from app.rag.milvus_writer import MilvusWriter
from app.services.document_service import (
    DocumentService,
    escape_milvus_str,
    sanitize_filename,
)

# ── 1. DocumentLoader: .xlsx mapping & 3-level chunking ───────────────────────


def test_document_loader_xlsx_mapping():
    loader = DocumentLoader()
    assert ".xlsx" in loader.LOADER_MAPPING
    assert ".xls" in loader.LOADER_MAPPING
    assert loader.LOADER_MAPPING[".xlsx"][0] is UnstructuredExcelLoader
    assert loader.LOADER_MAPPING[".xls"][0] is UnstructuredExcelLoader


def test_document_loader_three_level_chunking_with_collection_prefix(tmp_path: Path):
    sample_file = tmp_path / "handbook.txt"
    sample_file.write_text(("这是一段用于测试三级递归分块的示例文本。" * 80) + "\n\n" + ("第二段内容。" * 60), encoding="utf-8")

    loader = DocumentLoader(chunk_size=400, chunk_overlap=40)
    chunks = loader.load_document(sample_file, filename="handbook.txt", collection_name="kb_42")

    assert chunks
    levels = {c["chunk_level"] for c in chunks}
    assert levels == {1, 2, 3}

    for chunk in chunks:
        assert chunk["collection_name"] == "kb_42"
        assert chunk["chunk_id"].startswith("kb_42::handbook.txt::p0::l")
        if chunk["chunk_level"] == 1:
            assert chunk["parent_chunk_id"] == ""
            assert chunk["root_chunk_id"] == chunk["chunk_id"]
        else:
            assert chunk["parent_chunk_id"].startswith("kb_42::handbook.txt::p0::l")
            assert chunk["root_chunk_id"].startswith("kb_42::handbook.txt::p0::l1::n")


# ── 2. EmbeddingService: thread-safe singleton & HF cache dir ─────────────────


def test_embedding_service_singleton_and_cache_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_cache"))
    get_settings.cache_clear()

    # Reset module singletons
    monkeypatch.setattr(embedding_module, "_dense_embedder", None)
    monkeypatch.setattr(embedding_module, "_embedding_service", None)

    created_calls: list[dict] = []

    class FakeHFEmbeddings:
        def __init__(self, **kwargs):
            created_calls.append(kwargs)

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[0.1, 0.2] for _ in texts]

        def embed_query(self, text: str) -> list[float]:
            return [0.3, 0.4]

    monkeypatch.setattr(embedding_module, "HuggingFaceEmbeddings", FakeHFEmbeddings)

    results: list[embedding_module.EmbeddingService] = []
    barrier = threading.Barrier(4)

    def _worker(kb: str):
        barrier.wait()
        results.append(embedding_module.get_embedding_service(kb))

    threads = [threading.Thread(target=_worker, args=(f"kb_{i}",)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(results) == 4
    assert len({id(svc) for svc in results}) == 1
    assert len(created_calls) == 1
    assert created_calls[0]["cache_folder"] == str((tmp_path / "hf_cache").resolve())

    svc = results[0]
    assert svc.get_embeddings(["a", "b"]) == [[0.1, 0.2], [0.1, 0.2]]
    assert svc.get_query_embedding("hello") == [0.3, 0.4]
    # Hand-rolled BM25 code must be completely removed
    assert not hasattr(svc, "increment_add_documents")
    assert not hasattr(svc, "get_sparse_embedding")

    get_settings.cache_clear()


# ── 3. MilvusManager & MilvusWriter: Milvus 2.5 native BM25 ───────────────────


def test_milvus_init_collection_native_bm25_schema():
    fake_schema = MagicMock()
    fake_index_params = MagicMock()
    fake_client = MagicMock()
    fake_client.has_collection.return_value = False
    fake_client.create_schema.return_value = fake_schema
    fake_client.prepare_index_params.return_value = fake_index_params

    manager = MilvusManager()
    manager.client = fake_client

    manager.init_collection("kb_7", dense_dim=1024)

    # Verify text field analyzer config
    text_field_calls = [
        call for call in fake_schema.add_field.call_args_list if call.args and call.args[0] == "text"
    ]
    assert len(text_field_calls) == 1
    assert text_field_calls[0].args[1] == DataType.VARCHAR
    assert text_field_calls[0].kwargs["max_length"] == 65535
    assert text_field_calls[0].kwargs["enable_analyzer"] is True
    assert text_field_calls[0].kwargs["analyzer_params"] == {"type": "chinese"}

    # Verify sparse_embedding field
    sparse_field_calls = [
        call for call in fake_schema.add_field.call_args_list if call.args and call.args[0] == "sparse_embedding"
    ]
    assert len(sparse_field_calls) == 1
    assert sparse_field_calls[0].args[1] == DataType.SPARSE_FLOAT_VECTOR

    # Verify BM25 Function attached to schema
    fake_schema.add_function.assert_called_once()
    bm25_fn = fake_schema.add_function.call_args.args[0]
    assert bm25_fn.name == "text_bm25_emb"
    assert bm25_fn.type == FunctionType.BM25
    assert bm25_fn.input_field_names == ["text"]
    assert bm25_fn.output_field_names == ["sparse_embedding"]

    # Verify dense HNSW & sparse BM25 indexes
    index_calls = {call.kwargs["field_name"]: call.kwargs for call in fake_index_params.add_index.call_args_list}
    assert index_calls["dense_embedding"]["index_type"] == "HNSW"
    assert index_calls["dense_embedding"]["metric_type"] == "IP"
    assert index_calls["dense_embedding"]["params"] == {"M": 16, "efConstruction": 256}
    assert index_calls["sparse_embedding"]["index_type"] == "SPARSE_INVERTED_INDEX"
    assert index_calls["sparse_embedding"]["metric_type"] == "BM25"

    fake_client.create_collection.assert_called_once_with(
        collection_name="kb_7",
        schema=fake_schema,
        index_params=fake_index_params,
    )


def test_milvus_hybrid_retrieve_uses_query_text_and_bm25():
    fake_client = MagicMock()
    fake_client.hybrid_search.return_value = [
        [
            {
                "id": 1,
                "distance": 0.032,
                "entity": {
                    "text": "谛听系统支持 Milvus 2.5 原生 BM25",
                    "filename": "arch.md",
                    "file_type": ".md",
                    "page_number": 0,
                    "chunk_id": "kb_1::arch.md::p0::l3::n0",
                    "parent_chunk_id": "kb_1::arch.md::p0::l2::n0",
                    "root_chunk_id": "kb_1::arch.md::p0::l1::n0",
                    "chunk_level": 3,
                    "chunk_idx": 2,
                },
            }
        ]
    ]

    manager = MilvusManager()
    manager.client = fake_client

    docs = manager.hybrid_retrieve(
        "kb_1",
        dense_embedding=[0.5, 0.5],
        query_text="Milvus 原生 BM25",
        top_k=5,
        filter_expr="chunk_level == 3",
    )

    assert len(docs) == 1
    assert docs[0]["text"] == "谛听系统支持 Milvus 2.5 原生 BM25"
    reqs = fake_client.hybrid_search.call_args.kwargs["reqs"]
    assert len(reqs) == 2
    sparse_req = reqs[1]
    assert sparse_req.anns_field == "sparse_embedding"
    assert sparse_req.data == ["Milvus 原生 BM25"]
    assert sparse_req.param == {"metric_type": "BM25"}


def test_milvus_get_chunks_by_ids_passes_collection_name():
    fake_client = MagicMock()
    fake_client.query.return_value = [{"chunk_id": "kb_9::a.txt::p0::l3::n0", "text": "hello"}]

    manager = MilvusManager()
    manager.client = fake_client

    rows = manager.get_chunks_by_ids("kb_9", ["kb_9::a.txt::p0::l3::n0"])
    assert len(rows) == 1
    assert fake_client.query.call_args.kwargs["collection_name"] == "kb_9"


def test_milvus_writer_omits_sparse_embedding_and_batches(monkeypatch: pytest.MonkeyPatch):
    fake_manager = MagicMock()
    fake_emb_service = MagicMock()
    fake_emb_service.get_embeddings.side_effect = lambda texts: [[0.1] * 4 for _ in texts]
    monkeypatch.setattr("app.rag.milvus_writer.get_embedding_service", lambda _col: fake_emb_service)

    writer = MilvusWriter(milvus_manager=fake_manager)
    docs = [
        {
            "text": f"chunk {i}",
            "filename": "doc.txt",
            "file_type": ".txt",
            "chunk_id": f"kb_1::doc.txt::p0::l3::n{i}",
            "chunk_level": 3,
        }
        for i in range(60)
    ]
    progress_events: list[tuple[int, int]] = []
    writer.write_documents(
        docs,
        batch_size=50,
        progress_callback=lambda done, total: progress_events.append((done, total)),
        collection_name="kb_1",
    )

    assert fake_manager.insert.call_count == 2
    first_batch = fake_manager.insert.call_args_list[0].args[1]
    assert len(first_batch) == 50
    assert "dense_embedding" in first_batch[0]
    assert "sparse_embedding" not in first_batch[0]
    assert progress_events == [(50, 60), (60, 60)]


# ── 4. Auto-Merge preserves rerank_score ordering ─────────────────────────────


def test_auto_merge_preserves_rerank_score_ordering(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AUTO_MERGE_ENABLED", "true")
    monkeypatch.setenv("AUTO_MERGE_THRESHOLD", "2")
    get_settings.cache_clear()

    parent_store_mock = MagicMock()
    parent_store_mock.get_documents_by_ids.return_value = [
        {
            "chunk_id": "kb_1::guide.pdf::p0::l2::n0",
            "parent_chunk_id": "kb_1::guide.pdf::p0::l1::n0",
            "root_chunk_id": "kb_1::guide.pdf::p0::l1::n0",
            "chunk_level": 2,
            "filename": "guide.pdf",
            "page_number": 0,
            "text": "Merged L2 parent text",
        }
    ]
    monkeypatch.setattr(retrieval_module, "_parent_chunk_store", parent_store_mock)

    # Two children of P1 have LOW RRF score (0.01) but HIGH rerank_score (0.85, 0.94).
    # Standalone chunk C has HIGH RRF score (0.99) but LOW rerank_score (0.42).
    reranked_docs = [
        {
            "chunk_id": "kb_1::guide.pdf::p0::l3::n0",
            "parent_chunk_id": "kb_1::guide.pdf::p0::l2::n0",
            "filename": "guide.pdf",
            "page_number": 0,
            "text": "child 0",
            "score": 0.01,
            "rerank_score": 0.85,
            "rrf_rank": 5,
        },
        {
            "chunk_id": "kb_1::guide.pdf::p0::l3::n1",
            "parent_chunk_id": "kb_1::guide.pdf::p0::l2::n0",
            "filename": "guide.pdf",
            "page_number": 0,
            "text": "child 1",
            "score": 0.02,
            "rerank_score": 0.94,
            "rrf_rank": 4,
        },
        {
            "chunk_id": "kb_1::other.pdf::p0::l3::n0",
            "parent_chunk_id": "kb_1::other.pdf::p0::l2::n9",
            "filename": "other.pdf",
            "page_number": 0,
            "text": "standalone high RRF low rerank",
            "score": 0.99,
            "rerank_score": 0.42,
            "rrf_rank": 1,
        },
    ]

    merged, meta = retrieval_module._auto_merge_documents(reranked_docs, top_k=5, collection_name="kb_1")

    assert meta["auto_merge_applied"] is True
    assert len(merged) == 2
    # Merged parent MUST come first because max(rerank_score) == 0.94 > 0.42
    assert merged[0]["chunk_id"] == "kb_1::guide.pdf::p0::l2::n0"
    assert merged[0]["rerank_score"] == pytest.approx(0.94)
    assert merged[0]["score"] == pytest.approx(0.02)
    assert merged[0]["merged_from_children"] is True
    assert merged[1]["chunk_id"] == "kb_1::other.pdf::p0::l3::n0"
    assert merged[1]["rerank_score"] == pytest.approx(0.42)

    get_settings.cache_clear()


# ── 5. Async Rerank & Async Retrieval ─────────────────────────────────────────


@pytest.mark.asyncio
async def test_arerank_documents_success_and_fallback(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RERANK_MODEL", "jina-reranker-v2-base-multilingual")
    monkeypatch.setenv("RERANK_API_KEY", "test-key")
    monkeypatch.setenv("RERANK_BINDING_HOST", "https://api.jina.ai")
    get_settings.cache_clear()

    docs = [
        {"chunk_id": "c0", "text": "irrelevant", "score": 0.9},
        {"chunk_id": "c1", "text": "highly relevant", "score": 0.3},
    ]

    # Case A: success
    mock_response = httpx.Response(
        status_code=200,
        json={"results": [{"index": 1, "relevance_score": 0.97}, {"index": 0, "relevance_score": 0.12}]},
    )

    class FakeAsyncClientSuccess:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, *args, **kwargs):
            return mock_response

    monkeypatch.setattr(retrieval_module.httpx, "AsyncClient", FakeAsyncClientSuccess)

    reranked, meta = await retrieval_module.arerank_documents("test query", docs, top_k=2)
    assert meta["rerank_enabled"] is True
    assert meta["rerank_applied"] is True
    assert meta["rerank_error"] is None
    assert [d["chunk_id"] for d in reranked] == ["c1", "c0"]
    assert reranked[0]["rerank_score"] == pytest.approx(0.97)
    assert reranked[0]["rrf_rank"] == 2

    # Case B: network error -> fallback to original order
    class FakeAsyncClientFail:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, *args, **kwargs):
            raise httpx.ConnectTimeout("timeout")

    monkeypatch.setattr(retrieval_module.httpx, "AsyncClient", FakeAsyncClientFail)

    fallback_docs, fallback_meta = await retrieval_module.arerank_documents("test query", docs, top_k=2)
    assert [d["chunk_id"] for d in fallback_docs] == ["c0", "c1"]
    assert fallback_meta["rerank_error"] is not None

    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_aretrieve_documents_hybrid_and_dense_fallback(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RERANK_MODEL", "")
    monkeypatch.setenv("AUTO_MERGE_ENABLED", "false")
    get_settings.cache_clear()

    fake_emb = MagicMock()
    fake_emb.get_query_embedding.return_value = [0.2, 0.8]
    monkeypatch.setattr(retrieval_module, "get_embedding_service", lambda _col: fake_emb)

    fake_milvus = MagicMock()
    fake_milvus.hybrid_retrieve.return_value = [
        {"chunk_id": "c1", "text": "hybrid hit", "score": 0.88}
    ]
    monkeypatch.setattr(retrieval_module, "_milvus_manager", fake_milvus)

    res = await retrieval_module.aretrieve_documents("query", top_k=3, collection_name="kb_1")
    assert res["meta"]["retrieval_mode"] == "hybrid"
    assert res["docs"][0]["chunk_id"] == "c1"

    # Trigger fallback to dense_retrieve
    fake_milvus.hybrid_retrieve.side_effect = RuntimeError("bm25 unavailable")
    fake_milvus.dense_retrieve.return_value = [
        {"chunk_id": "c2", "text": "dense hit", "score": 0.77}
    ]
    res_fb = await retrieval_module.aretrieve_documents("query", top_k=3, collection_name="kb_1")
    assert res_fb["meta"]["retrieval_mode"] == "dense_fallback"
    assert res_fb["docs"][0]["chunk_id"] == "c2"

    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_async_query_expansion_helpers(monkeypatch: pytest.MonkeyPatch):
    fake_model = MagicMock()
    fake_model.ainvoke = AsyncMock(
        side_effect=[
            SimpleNamespace(content="什么是混合检索？"),
            SimpleNamespace(content="混合检索结合了稀疏和密集向量。"),
            SimpleNamespace(content="假设性文档正文。"),
        ]
    )
    monkeypatch.setattr(retrieval_module, "_get_stepback_model", lambda: fake_model)

    sb = await retrieval_module.astep_back_expand("Milvus BM25 怎么用？")
    assert sb["step_back_question"] == "什么是混合检索？"
    assert sb["step_back_answer"] == "混合检索结合了稀疏和密集向量。"
    assert "退步问题：" in sb["expanded_query"]

    hyde = await retrieval_module.agenerate_hypothetical_document("Milvus BM25 怎么用？")
    assert hyde == "假设性文档正文。"


# ── 6. DocumentService: sanitization, escaping, upload & delete flow ──────────


def test_sanitize_filename_and_escape_milvus_str():
    assert sanitize_filename("report.xlsx") == "report.xlsx"
    assert sanitize_filename("folder/sub/report.pdf") == "report.pdf"
    assert sanitize_filename(r"C:\fakepath\notes.md") == "notes.md"

    for bad in ("", "   ", "..", "../etc/passwd", "a/../../secret.txt", "..\\evil.pdf", "bad\x00.txt"):
        with pytest.raises(ValueError):
            sanitize_filename(bad)

    assert escape_milvus_str('a"b\\c.pdf') == 'a\\"b\\\\c.pdf'


def test_document_service_upload_and_delete_flow(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()

    # Keep UploadJobManager hermetic without attempting live Redis TCP connections
    from app.infrastructure import upload_jobs as upload_jobs_module

    fake_cache = MagicMock()
    fake_cache.set_json.return_value = False
    fake_cache.get_json.return_value = None
    monkeypatch.setattr(upload_jobs_module, "cache", fake_cache)

    fake_loader = MagicMock()
    fake_loader.load_document.return_value = [
        {"chunk_id": "kb_3::demo.txt::p0::l1::n0", "chunk_level": 1, "text": "p1", "filename": "demo.txt", "file_type": ".txt"},
        {"chunk_id": "kb_3::demo.txt::p0::l3::n0", "chunk_level": 3, "text": "leaf1", "filename": "demo.txt", "file_type": ".txt"},
    ]
    fake_parent_store = MagicMock()
    fake_milvus = MagicMock()
    fake_milvus.delete.return_value = {"delete_count": 1}
    fake_writer = MagicMock()
    upload_jobs = UploadJobManager()
    delete_jobs = UploadJobManager()

    svc = DocumentService(
        loader=fake_loader,
        parent_chunk_store=fake_parent_store,
        milvus_manager=fake_milvus,
        milvus_writer=fake_writer,
        upload_jobs=upload_jobs,
        delete_jobs=delete_jobs,
    )

    safe_name, target_path = svc.resolve_upload_path("subdir/demo.txt", collection_name="kb_3")
    assert safe_name == "demo.txt"
    assert target_path == (tmp_path / "data" / "documents" / "kb_3" / "demo.txt").resolve()

    # Sync ingest
    target_path.write_text("hello world", encoding="utf-8")
    summary = svc.ingest_file_sync(target_path, safe_name, collection_name="kb_3")
    assert summary == {"filename": "demo.txt", "leaf_count": 1, "parent_count": 1}
    fake_loader.load_document.assert_called_once_with(target_path, filename="demo.txt", collection_name="kb_3")
    fake_writer.write_documents.assert_called_once()

    # Async delete job (no BM25 stat calls)
    del_job = svc.create_delete_job('demo"quote.txt')
    svc.process_delete_job(del_job["job_id"], 'demo"quote.txt', collection_name="kb_3")
    finished = delete_jobs.get_job(del_job["job_id"])
    assert finished is not None
    assert finished["status"] == "completed"
    # Verify escaped filter expression in Milvus delete call
    last_delete_call = fake_milvus.delete.call_args
    assert last_delete_call.args[0] == "kb_3"
    assert last_delete_call.args[1] == 'filename == "demo\\"quote.txt"'

    get_settings.cache_clear()
