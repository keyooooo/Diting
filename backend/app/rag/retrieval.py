"""RAG 检索引擎：Milvus 2.5 混合检索 + 异步 Jina Rerank + Auto-Merge 父块合并 + 查询扩展。"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from collections import defaultdict
from typing import Any

import httpx
from langchain.chat_models import init_chat_model

from app.core.config import get_settings
from app.rag.embedding import get_embedding_service
from app.rag.milvus_client import MilvusManager
from app.rag.parent_chunk_store import ParentChunkStore

logger = logging.getLogger(__name__)

# 全局共享检索依赖（延迟连接，不在 import 阶段连外部服务）
_milvus_manager = MilvusManager()
_parent_chunk_store = ParentChunkStore()

_stepback_model = None
_stepback_model_key: tuple[str, str, str] | None = None


def _get_rerank_endpoint() -> str:
    host = (get_settings().rerank_binding_host or "").strip().rstrip("/")
    if not host:
        return ""
    return host if host.endswith("/v1/rerank") else f"{host}/v1/rerank"


def _doc_sort_key(item: dict[str, Any]) -> float:
    """优先按 rerank_score 排序；未经过精排时回退到 RRF/向量检索 score。"""
    rerank_score = item.get("rerank_score")
    if rerank_score is not None:
        return float(rerank_score)
    score = item.get("score")
    return float(score) if score is not None else 0.0


def _get_parent_docs(parent_ids: list[str], collection_name: str = "default") -> list[dict[str, Any]]:
    fn = _parent_chunk_store.get_documents_by_ids
    params = inspect.signature(fn).parameters
    if "collection_name" in params:
        return fn(parent_ids, collection_name=collection_name)
    return fn(parent_ids)


def _merge_to_parent_level(
    docs: list[dict[str, Any]],
    threshold: int = 2,
    collection_name: str = "default",
) -> tuple[list[dict[str, Any]], int]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for doc in docs:
        parent_id = (doc.get("parent_chunk_id") or "").strip()
        if parent_id:
            groups[parent_id].append(doc)

    merge_parent_ids = [parent_id for parent_id, children in groups.items() if len(children) >= threshold]
    if not merge_parent_ids:
        return docs, 0

    parent_docs = _get_parent_docs(merge_parent_ids, collection_name=collection_name)
    parent_map = {item.get("chunk_id", ""): item for item in parent_docs if item.get("chunk_id")}

    # 预先按父块聚合所有子块分数，确保合并后的父块继承 max(rerank_score) 和 max(score)
    merged_parent_cache: dict[str, dict[str, Any]] = {}
    for parent_id, children in groups.items():
        if parent_id not in parent_map:
            continue
        parent_doc = dict(parent_map[parent_id])

        child_scores = [float(c["score"]) for c in children if c.get("score") is not None]
        if child_scores:
            existing_score = parent_doc.get("score")
            parent_doc["score"] = max(
                [float(existing_score), *child_scores] if existing_score is not None else child_scores
            )

        child_rerank_scores = [float(c["rerank_score"]) for c in children if c.get("rerank_score") is not None]
        if child_rerank_scores:
            existing_rerank = parent_doc.get("rerank_score")
            parent_doc["rerank_score"] = max(
                [float(existing_rerank), *child_rerank_scores]
                if existing_rerank is not None
                else child_rerank_scores
            )

        child_rrf_ranks = [int(c["rrf_rank"]) for c in children if c.get("rrf_rank") is not None]
        if child_rrf_ranks:
            parent_doc["rrf_rank"] = min(child_rrf_ranks)

        parent_doc["merged_from_children"] = True
        parent_doc["merged_child_count"] = len(children)
        merged_parent_cache[parent_id] = parent_doc

    merged_docs: list[dict[str, Any]] = []
    merged_count = 0
    for doc in docs:
        parent_id = (doc.get("parent_chunk_id") or "").strip()
        if not parent_id or parent_id not in merged_parent_cache:
            merged_docs.append(doc)
            continue
        merged_docs.append(merged_parent_cache[parent_id])
        merged_count += 1

    deduped: list[dict[str, Any]] = []
    seen: set[Any] = set()
    for item in merged_docs:
        key = item.get("chunk_id") or (item.get("filename"), item.get("page_number"), item.get("text"))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)

    return deduped, merged_count


def _auto_merge_documents(
    docs: list[dict[str, Any]],
    top_k: int,
    collection_name: str = "default",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    settings = get_settings()
    enabled = settings.auto_merge_enabled
    threshold = settings.auto_merge_threshold

    if not enabled or not docs:
        return docs[:top_k], {
            "auto_merge_enabled": enabled,
            "auto_merge_applied": False,
            "auto_merge_threshold": threshold,
            "auto_merge_replaced_chunks": 0,
            "auto_merge_steps": 0,
        }

    # 两段自动合并：L3 -> L2，再 L2 -> L1
    merged_docs, merged_count_l3_l2 = _merge_to_parent_level(
        docs, threshold=threshold, collection_name=collection_name
    )
    merged_docs, merged_count_l2_l1 = _merge_to_parent_level(
        merged_docs, threshold=threshold, collection_name=collection_name
    )

    merged_docs.sort(key=_doc_sort_key, reverse=True)
    merged_docs = merged_docs[:top_k]

    replaced_count = merged_count_l3_l2 + merged_count_l2_l1
    return merged_docs, {
        "auto_merge_enabled": enabled,
        "auto_merge_applied": replaced_count > 0,
        "auto_merge_threshold": threshold,
        "auto_merge_replaced_chunks": replaced_count,
        "auto_merge_steps": int(merged_count_l3_l2 > 0) + int(merged_count_l2_l1 > 0),
    }


def _build_rerank_meta(docs_with_rank: list[dict[str, Any]]) -> dict[str, Any]:
    settings = get_settings()
    return {
        "rerank_enabled": bool(
            settings.rerank_model and settings.rerank_api_key and settings.rerank_binding_host
        ),
        "rerank_applied": False,
        "rerank_model": settings.rerank_model,
        "rerank_endpoint": _get_rerank_endpoint(),
        "rerank_error": None,
        "candidate_count": len(docs_with_rank),
    }


def _parse_rerank_response(
    response: httpx.Response,
    docs_with_rank: list[dict[str, Any]],
    top_k: int,
    meta: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if response.status_code >= 400:
        meta["rerank_error"] = f"HTTP {response.status_code}: {response.text}"
        return docs_with_rank[:top_k], meta

    items = response.json().get("results", [])
    reranked: list[dict[str, Any]] = []
    for item in items:
        idx = item.get("index")
        if isinstance(idx, int) and 0 <= idx < len(docs_with_rank):
            doc = dict(docs_with_rank[idx])
            score = item.get("relevance_score")
            if score is not None:
                doc["rerank_score"] = float(score)
            reranked.append(doc)

    if reranked:
        return reranked[:top_k], meta

    meta["rerank_error"] = "empty_rerank_results"
    return docs_with_rank[:top_k], meta


async def arerank_documents(
    query: str,
    docs: list[dict[str, Any]],
    top_k: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """异步调用 Jina/兼容 Rerank API 对候选文档精排，失败时平滑降级回原序。"""
    settings = get_settings()
    docs_with_rank = [{**doc, "rrf_rank": i} for i, doc in enumerate(docs, 1)]
    meta = _build_rerank_meta(docs_with_rank)
    if not docs_with_rank or not meta["rerank_enabled"]:
        return docs_with_rank[:top_k], meta

    payload = {
        "model": settings.rerank_model,
        "query": query,
        "documents": [doc.get("text", "") for doc in docs_with_rank],
        "top_n": min(top_k, len(docs_with_rank)),
        "return_documents": False,
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {settings.rerank_api_key}",
    }

    try:
        meta["rerank_applied"] = True
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.post(
                meta["rerank_endpoint"],
                headers=headers,
                json=payload,
            )
        return _parse_rerank_response(response, docs_with_rank, top_k, meta)
    except (httpx.HTTPError, json.JSONDecodeError, KeyError, ValueError, TypeError) as e:
        meta["rerank_error"] = str(e)
        return docs_with_rank[:top_k], meta


def _rerank_documents(
    query: str,
    docs: list[dict[str, Any]],
    top_k: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """同步精排包装：优先复用 arerank_documents；在已有事件循环中则使用同步 httpx.Client。"""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(arerank_documents(query, docs, top_k))

    settings = get_settings()
    docs_with_rank = [{**doc, "rrf_rank": i} for i, doc in enumerate(docs, 1)]
    meta = _build_rerank_meta(docs_with_rank)
    if not docs_with_rank or not meta["rerank_enabled"]:
        return docs_with_rank[:top_k], meta

    payload = {
        "model": settings.rerank_model,
        "query": query,
        "documents": [doc.get("text", "") for doc in docs_with_rank],
        "top_n": min(top_k, len(docs_with_rank)),
        "return_documents": False,
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {settings.rerank_api_key}",
    }
    try:
        meta["rerank_applied"] = True
        with httpx.Client(timeout=15.0) as client:
            response = client.post(
                meta["rerank_endpoint"],
                headers=headers,
                json=payload,
            )
        return _parse_rerank_response(response, docs_with_rank, top_k, meta)
    except (httpx.HTTPError, json.JSONDecodeError, KeyError, ValueError, TypeError) as e:
        meta["rerank_error"] = str(e)
        return docs_with_rank[:top_k], meta


def _get_stepback_model():
    global _stepback_model, _stepback_model_key
    settings = get_settings()
    if not settings.ark_api_key or not settings.model:
        return None
    key = (settings.model, settings.ark_api_key, settings.base_url)
    if _stepback_model is None or _stepback_model_key != key:
        _stepback_model = init_chat_model(
            model=settings.model,
            model_provider="openai",
            api_key=settings.ark_api_key,
            base_url=settings.base_url,
            temperature=0.2,
        )
        _stepback_model_key = key
    return _stepback_model


def _step_back_question_prompt(query: str) -> str:
    return (
        "请将用户的具体问题抽象成更高层次、更概括的‘退步问题’，"
        "用于探寻背后的通用原理或核心概念。只输出退步问题一句话，不要解释。\n"
        f"用户问题：{query}"
    )


def _step_back_answer_prompt(step_back_question: str) -> str:
    return (
        "请简要回答以下退步问题，提供通用原理/背景知识，"
        "控制在120字以内。只输出答案，不要列出推理过程。\n"
        f"退步问题：{step_back_question}"
    )


def _hyde_prompt(query: str) -> str:
    return (
        "请基于用户问题生成一段‘假设性文档’，内容应像真实资料片段，"
        "用于帮助检索相关信息。文档可以包含合理推测，但需与问题语义相关。"
        "只输出文档正文，不要标题或解释。\n"
        f"用户问题：{query}"
    )


def _generate_step_back_question(query: str) -> str:
    model = _get_stepback_model()
    if not model:
        return ""
    try:
        return (model.invoke(_step_back_question_prompt(query)).content or "").strip()
    except Exception:
        return ""


def _answer_step_back_question(step_back_question: str) -> str:
    model = _get_stepback_model()
    if not model or not step_back_question:
        return ""
    try:
        return (model.invoke(_step_back_answer_prompt(step_back_question)).content or "").strip()
    except Exception:
        return ""


async def _agenerate_step_back_question(query: str) -> str:
    model = _get_stepback_model()
    if not model:
        return ""
    try:
        return ((await model.ainvoke(_step_back_question_prompt(query))).content or "").strip()
    except Exception:
        return ""


async def _aanswer_step_back_question(step_back_question: str) -> str:
    model = _get_stepback_model()
    if not model or not step_back_question:
        return ""
    try:
        return ((await model.ainvoke(_step_back_answer_prompt(step_back_question))).content or "").strip()
    except Exception:
        return ""


def generate_hypothetical_document(query: str) -> str:
    model = _get_stepback_model()
    if not model:
        return ""
    try:
        return (model.invoke(_hyde_prompt(query)).content or "").strip()
    except Exception:
        return ""


async def agenerate_hypothetical_document(query: str) -> str:
    model = _get_stepback_model()
    if not model:
        return ""
    try:
        return ((await model.ainvoke(_hyde_prompt(query))).content or "").strip()
    except Exception:
        return ""


def _format_step_back_result(query: str, step_back_question: str, step_back_answer: str) -> dict[str, str]:
    if step_back_question or step_back_answer:
        expanded_query = (
            f"{query}\n\n"
            f"退步问题：{step_back_question}\n"
            f"退步问题答案：{step_back_answer}"
        )
    else:
        expanded_query = query
    return {
        "step_back_question": step_back_question,
        "step_back_answer": step_back_answer,
        "expanded_query": expanded_query,
    }


def step_back_expand(query: str) -> dict[str, str]:
    step_back_question = _generate_step_back_question(query)
    step_back_answer = _answer_step_back_question(step_back_question)
    return _format_step_back_result(query, step_back_question, step_back_answer)


async def astep_back_expand(query: str) -> dict[str, str]:
    step_back_question = await _agenerate_step_back_question(query)
    step_back_answer = await _aanswer_step_back_question(step_back_question)
    return _format_step_back_result(query, step_back_question, step_back_answer)


def _failed_retrieval_response(candidate_k: int) -> dict[str, Any]:
    settings = get_settings()
    return {
        "docs": [],
        "meta": {
            "rerank_enabled": bool(
                settings.rerank_model and settings.rerank_api_key and settings.rerank_binding_host
            ),
            "rerank_applied": False,
            "rerank_model": settings.rerank_model,
            "rerank_endpoint": _get_rerank_endpoint(),
            "rerank_error": "retrieve_failed",
            "retrieval_mode": "failed",
            "candidate_k": candidate_k,
            "leaf_retrieve_level": settings.leaf_retrieve_level,
            "auto_merge_enabled": settings.auto_merge_enabled,
            "auto_merge_applied": False,
            "auto_merge_threshold": settings.auto_merge_threshold,
            "auto_merge_replaced_chunks": 0,
            "auto_merge_steps": 0,
            "candidate_count": 0,
        },
    }


def _sync_hybrid_search(
    query: str,
    collection_name: str,
    candidate_k: int,
    filter_expr: str,
) -> list[dict[str, Any]]:
    _milvus_manager.init_collection(collection_name)
    embedding_service = get_embedding_service(collection_name)
    dense_embedding = embedding_service.get_query_embedding(query)
    return _milvus_manager.hybrid_retrieve(
        collection_name,
        dense_embedding=dense_embedding,
        query_text=query,
        top_k=candidate_k,
        filter_expr=filter_expr,
    )


def _sync_dense_search(
    query: str,
    collection_name: str,
    candidate_k: int,
    filter_expr: str,
) -> list[dict[str, Any]]:
    _milvus_manager.init_collection(collection_name)
    embedding_service = get_embedding_service(collection_name)
    dense_embedding = embedding_service.get_query_embedding(query)
    return _milvus_manager.dense_retrieve(
        collection_name,
        dense_embedding=dense_embedding,
        top_k=candidate_k,
        filter_expr=filter_expr,
    )


async def aretrieve_documents(
    query: str,
    top_k: int = 5,
    *,
    collection_name: str,
) -> dict[str, Any]:
    """异步检索引擎：CPU/Milvus/PG 操作 offload 到线程，Rerank 使用原生 async httpx。"""
    settings = get_settings()
    candidate_k = max(top_k * 3, top_k)
    leaf_level = settings.leaf_retrieve_level
    filter_expr = f"chunk_level == {leaf_level}"

    try:
        retrieved = await asyncio.to_thread(
            _sync_hybrid_search, query, collection_name, candidate_k, filter_expr
        )
        reranked, rerank_meta = await arerank_documents(query=query, docs=retrieved, top_k=top_k)
        merged_docs, merge_meta = await asyncio.to_thread(
            _auto_merge_documents, reranked, top_k, collection_name
        )

        rerank_meta["retrieval_mode"] = "hybrid"
        rerank_meta["candidate_k"] = candidate_k
        rerank_meta["leaf_retrieve_level"] = leaf_level
        rerank_meta.update(merge_meta)
        return {"docs": merged_docs, "meta": rerank_meta}
    except Exception as hybrid_err:
        logger.warning("混合检索失败，尝试降级为密集向量检索: %s", hybrid_err)
        try:
            retrieved = await asyncio.to_thread(
                _sync_dense_search, query, collection_name, candidate_k, filter_expr
            )
            reranked, rerank_meta = await arerank_documents(query=query, docs=retrieved, top_k=top_k)
            merged_docs, merge_meta = await asyncio.to_thread(
                _auto_merge_documents, reranked, top_k, collection_name
            )

            rerank_meta["retrieval_mode"] = "dense_fallback"
            rerank_meta["candidate_k"] = candidate_k
            rerank_meta["leaf_retrieve_level"] = leaf_level
            rerank_meta.update(merge_meta)
            return {"docs": merged_docs, "meta": rerank_meta}
        except Exception as dense_err:
            logger.error("密集向量降级检索也失败: %s", dense_err)
            return _failed_retrieval_response(candidate_k)


def retrieve_documents(
    query: str,
    top_k: int = 5,
    *,
    collection_name: str,
) -> dict[str, Any]:
    """同步检索引擎入口（向后兼容）。"""
    settings = get_settings()
    candidate_k = max(top_k * 3, top_k)
    leaf_level = settings.leaf_retrieve_level
    filter_expr = f"chunk_level == {leaf_level}"

    try:
        retrieved = _sync_hybrid_search(query, collection_name, candidate_k, filter_expr)
        reranked, rerank_meta = _rerank_documents(query=query, docs=retrieved, top_k=top_k)
        merged_docs, merge_meta = _auto_merge_documents(
            docs=reranked, top_k=top_k, collection_name=collection_name
        )

        rerank_meta["retrieval_mode"] = "hybrid"
        rerank_meta["candidate_k"] = candidate_k
        rerank_meta["leaf_retrieve_level"] = leaf_level
        rerank_meta.update(merge_meta)
        return {"docs": merged_docs, "meta": rerank_meta}
    except Exception as hybrid_err:
        logger.warning("混合检索失败，尝试降级为密集向量检索: %s", hybrid_err)
        try:
            retrieved = _sync_dense_search(query, collection_name, candidate_k, filter_expr)
            reranked, rerank_meta = _rerank_documents(query=query, docs=retrieved, top_k=top_k)
            merged_docs, merge_meta = _auto_merge_documents(
                docs=reranked, top_k=top_k, collection_name=collection_name
            )

            rerank_meta["retrieval_mode"] = "dense_fallback"
            rerank_meta["candidate_k"] = candidate_k
            rerank_meta["leaf_retrieve_level"] = leaf_level
            rerank_meta.update(merge_meta)
            return {"docs": merged_docs, "meta": rerank_meta}
        except Exception as dense_err:
            logger.error("密集向量降级检索也失败: %s", dense_err)
            return _failed_retrieval_response(candidate_k)
