"""Hermetic async unit tests for Spec 4: LangGraph Self-Reflective RAG Pipeline."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

import app.rag.pipeline as pipeline
import app.rag.retrieval as retrieval_module


class _FakeStructuredRunnable:
    def __init__(self, handler):
        self._handler = handler

    async def ainvoke(self, messages: Any):
        result = self._handler(messages)
        if asyncio.iscoroutine(result):
            return await result
        return result


class _FakeChatModel:
    def __init__(self, handler):
        self._handler = handler

    def with_structured_output(self, schema: Any):
        return _FakeStructuredRunnable(lambda messages: self._handler(schema, messages))


def _make_doc(chunk_id: str, filename: str, page: int, text: str, score: float = 0.8) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "filename": filename,
        "page_number": page,
        "text": text,
        "score": score,
    }


def _default_meta(mode: str = "hybrid") -> dict[str, Any]:
    return {
        "rerank_enabled": True,
        "rerank_applied": True,
        "rerank_model": "bge-reranker-v2-m3",
        "rerank_endpoint": "http://rerank.local/v1/rerank",
        "rerank_error": None,
        "retrieval_mode": mode,
        "candidate_k": 15,
        "leaf_retrieve_level": 3,
        "auto_merge_enabled": True,
        "auto_merge_applied": False,
        "auto_merge_threshold": 2,
        "auto_merge_replaced_chunks": 0,
        "auto_merge_steps": 0,
    }


async def test_zero_initial_docs_short_circuits_to_rewrite_without_grading(monkeypatch: pytest.MonkeyPatch):
    """0 initial docs must route directly to rewrite_question and skip grade_documents LLM."""
    grader_calls = 0
    retrieve_queries: list[str] = []

    async def fake_aretrieve(query: str, top_k: int = 5, *, collection_name: str) -> dict[str, Any]:
        retrieve_queries.append(query)
        if len(retrieve_queries) == 1:
            return {"docs": [], "meta": _default_meta()}
        return {
            "docs": [_make_doc("c1", "guide.pdf", 1, "Expanded answer chunk")],
            "meta": _default_meta(),
        }

    def grader_handler(schema, messages):
        nonlocal grader_calls
        grader_calls += 1
        raise AssertionError("grade_documents must NOT be called when initial retrieval returns 0 docs")

    def router_handler(schema, messages):
        return pipeline.RewriteStrategy(strategy="step_back")

    async def fake_astep_back(query: str) -> dict[str, str]:
        return {
            "step_back_question": "What is the general concept?",
            "step_back_answer": "General background explanation.",
            "expanded_query": f"{query} :: expanded",
        }

    monkeypatch.setattr(retrieval_module, "aretrieve_documents", fake_aretrieve, raising=False)
    monkeypatch.setattr(retrieval_module, "astep_back_expand", fake_astep_back, raising=False)
    monkeypatch.setattr(pipeline, "_get_grader_model", lambda: _FakeChatModel(grader_handler))
    monkeypatch.setattr(pipeline, "_get_router_model", lambda: _FakeChatModel(router_handler))

    result = await pipeline.arun_rag_graph("obscure question", collection_name="kb_1")

    assert grader_calls == 0
    assert len(retrieve_queries) == 2
    assert result["expansion_type"] == "step_back"
    assert len(result["docs"]) == 1
    assert result["docs"][0]["chunk_id"] == "c1"
    assert result["rag_trace"]["retrieval_stage"] == "expanded"
    assert result["rag_trace"]["rewrite_needed"] is True


async def test_grader_yes_terminates_without_rewriting(monkeypatch: pytest.MonkeyPatch):
    """When grader returns 'yes', graph terminates at END without rewriting or expanded retrieval."""
    grader_calls = 0
    router_calls = 0
    initial_docs = [
        _make_doc("c1", "manual.pdf", 2, "Relevant chunk 1"),
        _make_doc("c2", "manual.pdf", 3, "Relevant chunk 2"),
    ]

    async def fake_aretrieve(query: str, top_k: int = 5, *, collection_name: str) -> dict[str, Any]:
        assert collection_name == "kb_42"
        return {"docs": initial_docs, "meta": _default_meta()}

    def grader_handler(schema, messages):
        nonlocal grader_calls
        grader_calls += 1
        return pipeline.GradeDocuments(binary_score="yes")

    def router_handler(schema, messages):
        nonlocal router_calls
        router_calls += 1
        raise AssertionError("rewrite_question must NOT be called when grader returns 'yes'")

    monkeypatch.setattr(retrieval_module, "aretrieve_documents", fake_aretrieve, raising=False)
    monkeypatch.setattr(pipeline, "_get_grader_model", lambda: _FakeChatModel(grader_handler))
    monkeypatch.setattr(pipeline, "_get_router_model", lambda: _FakeChatModel(router_handler))

    result = await pipeline.arun_rag_graph("how does auth work?", collection_name="kb_42")

    assert grader_calls == 1
    assert router_calls == 0
    assert result["route"] == "generate_answer"
    assert len(result["docs"]) == 2
    assert result["expansion_type"] is None
    assert result["rag_trace"]["retrieval_stage"] == "initial"
    assert result["rag_trace"]["grade_score"] == "yes"
    assert result["rag_trace"]["rewrite_needed"] is False


async def test_complex_strategy_runs_parallel_expansion_dedupes_and_unified_reranks(
    monkeypatch: pytest.MonkeyPatch,
):
    """Grader 'no' + 'complex' runs Step-back & HyDE concurrently, deduplicates, and unified-reranks against original question."""
    original_question = "Compare Milvus 2.5 native BM25 with legacy BM25 in Diting"

    # Track concurrency overlap in rewrite_question
    rewrite_in_flight = 0
    rewrite_max_in_flight = 0

    async def fake_astep_back(query: str) -> dict[str, str]:
        nonlocal rewrite_in_flight, rewrite_max_in_flight
        rewrite_in_flight += 1
        rewrite_max_in_flight = max(rewrite_max_in_flight, rewrite_in_flight)
        await asyncio.sleep(0.05)
        rewrite_in_flight -= 1
        return {
            "step_back_question": "How does hybrid search combine dense and sparse vectors?",
            "step_back_answer": "Hybrid search uses dense embeddings plus BM25 sparse scoring.",
            "expanded_query": "STEPBACK_QUERY",
        }

    async def fake_ahyde(query: str) -> str:
        nonlocal rewrite_in_flight, rewrite_max_in_flight
        rewrite_in_flight += 1
        rewrite_max_in_flight = max(rewrite_max_in_flight, rewrite_in_flight)
        await asyncio.sleep(0.05)
        rewrite_in_flight -= 1
        return "HYDE_DOC_QUERY"

    # Track concurrency overlap in retrieve_expanded
    retrieve_in_flight = 0
    retrieve_max_in_flight = 0

    shared_doc_1 = _make_doc("shared-1", "arch.md", 1, "Shared chunk 1")
    shared_doc_2 = _make_doc("shared-2", "arch.md", 2, "Shared chunk 2")
    hyde_only = [
        _make_doc("h-1", "hyde.md", 1, "HyDE unique 1"),
        _make_doc("h-2", "hyde.md", 2, "HyDE unique 2"),
    ]
    stepback_only = [
        _make_doc("s-1", "step.md", 1, "Step-back unique 1"),
        _make_doc("s-2", "step.md", 2, "Step-back unique 2"),
    ]

    async def fake_aretrieve(query: str, top_k: int = 5, *, collection_name: str) -> dict[str, Any]:
        nonlocal retrieve_in_flight, retrieve_max_in_flight
        if query == original_question:
            return {
                "docs": [_make_doc("init-1", "old.md", 1, "Irrelevant initial chunk")],
                "meta": _default_meta(),
            }
        retrieve_in_flight += 1
        retrieve_max_in_flight = max(retrieve_max_in_flight, retrieve_in_flight)
        await asyncio.sleep(0.05)
        retrieve_in_flight -= 1
        if query == "HYDE_DOC_QUERY":
            return {"docs": [shared_doc_1, shared_doc_2, *hyde_only], "meta": _default_meta()}
        if query == "STEPBACK_QUERY":
            return {"docs": [shared_doc_1, shared_doc_2, *stepback_only], "meta": _default_meta()}
        raise AssertionError(f"Unexpected query: {query}")

    rerank_calls: list[dict[str, Any]] = []

    async def fake_arerank(query: str, docs: list[dict[str, Any]], top_k: int = 5):
        rerank_calls.append({"query": query, "doc_ids": [d["chunk_id"] for d in docs], "top_k": top_k})
        # Reverse order to verify unified rerank ordering is actually used, and truncate to top_k
        reversed_docs = [
            {**doc, "rerank_score": round(1.0 - idx * 0.1, 2)}
            for idx, doc in enumerate(reversed(docs))
        ][:top_k]
        return reversed_docs, {
            "rerank_enabled": True,
            "rerank_applied": True,
            "rerank_model": "bge-reranker-v2-m3",
            "rerank_endpoint": "http://rerank.local/v1/rerank",
            "rerank_error": None,
        }

    monkeypatch.setattr(retrieval_module, "aretrieve_documents", fake_aretrieve, raising=False)
    monkeypatch.setattr(retrieval_module, "arerank_documents", fake_arerank, raising=False)
    monkeypatch.setattr(retrieval_module, "astep_back_expand", fake_astep_back, raising=False)
    monkeypatch.setattr(retrieval_module, "agenerate_hypothetical_document", fake_ahyde, raising=False)
    monkeypatch.setattr(
        pipeline,
        "_get_grader_model",
        lambda: _FakeChatModel(lambda schema, messages: pipeline.GradeDocuments(binary_score="no")),
    )
    monkeypatch.setattr(
        pipeline,
        "_get_router_model",
        lambda: _FakeChatModel(lambda schema, messages: pipeline.RewriteStrategy(strategy="complex")),
    )

    result = await pipeline.arun_rag_graph(original_question, collection_name="kb_complex")

    # Concurrency verified in both rewrite_question and retrieve_expanded
    assert rewrite_max_in_flight == 2
    assert retrieve_max_in_flight == 2

    # Deduplication + unified rerank against original question verified
    assert len(rerank_calls) == 1
    assert rerank_calls[0]["query"] == original_question
    assert rerank_calls[0]["top_k"] == 5
    # 4 + 4 docs with 2 shared => 6 unique docs fed into unified reranker
    assert len(rerank_calls[0]["doc_ids"]) == 6
    assert set(rerank_calls[0]["doc_ids"]) == {"shared-1", "shared-2", "h-1", "h-2", "s-1", "s-2"}

    # Final output is top 5 in reranked order
    assert len(result["docs"]) == 5
    assert [d["chunk_id"] for d in result["docs"]] == ["s-2", "s-1", "h-2", "h-1", "shared-2"]
    assert result["docs"][0]["rerank_score"] == 1.0
    assert result["rag_trace"]["unified_rerank_applied"] is True
    assert result["rag_trace"]["expansion_type"] == "complex"


async def test_astream_custom_mode_emits_rag_step_events(monkeypatch: pytest.MonkeyPatch):
    """rag_graph.astream(..., stream_mode='custom') emits {'type': 'rag_step', 'step': ...} via get_stream_writer()."""

    async def fake_aretrieve(query: str, top_k: int = 5, *, collection_name: str) -> dict[str, Any]:
        return {
            "docs": [_make_doc("c1", "doc.pdf", 1, "Relevant content")],
            "meta": _default_meta(),
        }

    monkeypatch.setattr(retrieval_module, "aretrieve_documents", fake_aretrieve, raising=False)
    monkeypatch.setattr(
        pipeline,
        "_get_grader_model",
        lambda: _FakeChatModel(lambda schema, messages: pipeline.GradeDocuments(binary_score="yes")),
    )

    initial_state = pipeline._build_initial_state("what is Diting?", collection_name="kb_stream")
    events: list[dict[str, Any]] = []
    async for event in pipeline.rag_graph.astream(initial_state, stream_mode="custom"):
        events.append(event)

    assert len(events) >= 5
    for event in events:
        assert event["type"] == "rag_step"
        step = event["step"]
        assert set(step.keys()) == {"icon", "label", "detail"}
        assert isinstance(step["icon"], str) and step["icon"]
        assert isinstance(step["label"], str) and step["label"]
        assert isinstance(step["detail"], str)

    labels = [e["step"]["label"] for e in events]
    assert "正在检索知识库..." in labels
    assert "正在评估文档相关性..." in labels
    assert "文档相关性评估通过" in labels


def test_sync_run_rag_graph_wrapper_and_sync_retrieval_fallback(monkeypatch: pytest.MonkeyPatch):
    """Sync wrapper run_rag_graph works and falls back cleanly when async retrieval helpers are absent."""
    monkeypatch.delattr(retrieval_module, "aretrieve_documents", raising=False)
    monkeypatch.setattr(
        retrieval_module,
        "retrieve_documents",
        lambda query, top_k=5, *, collection_name: {
            "docs": [_make_doc("sync-1", "sync.pdf", 1, "Sync fallback doc")],
            "meta": _default_meta(),
        },
    )
    monkeypatch.setattr(
        pipeline,
        "_get_grader_model",
        lambda: _FakeChatModel(lambda schema, messages: pipeline.GradeDocuments(binary_score="yes")),
    )

    result = pipeline.run_rag_graph("sync test", collection_name="kb_sync")
    assert len(result["docs"]) == 1
    assert result["docs"][0]["chunk_id"] == "sync-1"
    assert result["route"] == "generate_answer"
