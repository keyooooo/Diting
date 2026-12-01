"""Self-reflective LangGraph RAG pipeline with full async execution and native streaming."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal, TypedDict

from langchain.chat_models import init_chat_model
from langgraph.config import get_stream_writer
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

import app.rag.retrieval as retrieval_module
from app.core.config import get_settings

_grader_model = None
_router_model = None

TOP_K = 5


def _emit_step(icon: str, label: str, detail: str = "") -> None:
    """Emit a structured RAG step event via LangGraph's native custom stream writer."""
    try:
        writer = get_stream_writer()
    except Exception:
        return
    if writer is not None:
        try:
            writer({"type": "rag_step", "step": {"icon": icon, "label": label, "detail": detail}})
        except Exception:
            pass


def _get_grader_model():
    global _grader_model
    settings = get_settings()
    grade_model = settings.resolved_grade_model
    if not settings.ark_api_key or not grade_model:
        return None
    if _grader_model is None:
        _grader_model = init_chat_model(
            model=grade_model,
            model_provider="openai",
            api_key=settings.ark_api_key,
            base_url=settings.base_url or None,
            temperature=0,
            stream_usage=True,
        )
    return _grader_model


def _get_router_model():
    global _router_model
    settings = get_settings()
    if not settings.ark_api_key or not settings.model:
        return None
    if _router_model is None:
        _router_model = init_chat_model(
            model=settings.model,
            model_provider="openai",
            api_key=settings.ark_api_key,
            base_url=settings.base_url or None,
            temperature=0,
            stream_usage=True,
        )
    return _router_model


async def _aretrieve_documents(query: str, top_k: int = TOP_K, *, collection_name: str) -> dict[str, Any]:
    aretrieve = getattr(retrieval_module, "aretrieve_documents", None)
    if callable(aretrieve):
        return await aretrieve(query, top_k=top_k, collection_name=collection_name)
    return await asyncio.to_thread(
        retrieval_module.retrieve_documents,
        query,
        top_k=top_k,
        collection_name=collection_name,
    )


async def _arerank_documents(
    query: str,
    docs: list[dict[str, Any]],
    top_k: int = TOP_K,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    arerank = getattr(retrieval_module, "arerank_documents", None)
    if callable(arerank):
        return await arerank(query=query, docs=docs, top_k=top_k)
    sync_rerank = getattr(retrieval_module, "_rerank_documents", None) or getattr(
        retrieval_module, "rerank_documents", None
    )
    if callable(sync_rerank):
        return await asyncio.to_thread(sync_rerank, query=query, docs=docs, top_k=top_k)
    return docs[:top_k], {"rerank_enabled": False, "rerank_applied": False}


async def _astep_back_expand(query: str) -> dict[str, Any]:
    astep_back = getattr(retrieval_module, "astep_back_expand", None)
    if callable(astep_back):
        return await astep_back(query)
    return await asyncio.to_thread(retrieval_module.step_back_expand, query)


async def _agenerate_hypothetical_document(query: str) -> str:
    ahyde = getattr(retrieval_module, "agenerate_hypothetical_document", None)
    if callable(ahyde):
        return await ahyde(query)
    return await asyncio.to_thread(retrieval_module.generate_hypothetical_document, query)


GRADE_PROMPT = (
    "You are a grader assessing relevance of a retrieved document to a user question. \n "
    "Here is the retrieved document: \n\n {context} \n\n"
    "Here is the user question: {question} \n"
    "If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. \n"
    "Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."
)


class GradeDocuments(BaseModel):
    """Grade documents using a binary score for relevance check."""

    binary_score: str = Field(
        description="Relevance score: 'yes' if relevant, or 'no' if not relevant"
    )


class RewriteStrategy(BaseModel):
    """Choose a query expansion strategy."""

    strategy: Literal["step_back", "hyde", "complex"]


class RAGState(TypedDict):
    question: str
    query: str
    context: str
    docs: list[dict[str, Any]]
    route: str | None
    collection_name: str
    expansion_type: str | None
    expanded_query: str | None
    step_back_question: str | None
    step_back_answer: str | None
    hypothetical_doc: str | None
    rag_trace: dict[str, Any] | None


def _format_docs(docs: list[dict[str, Any]]) -> str:
    """Format retrieved chunks into an LLM-ready context string."""
    if not docs:
        return ""
    chunks = []
    for i, doc in enumerate(docs, 1):
        source = doc.get("filename", "Unknown")
        page = doc.get("page_number", "N/A")
        text = doc.get("text", "")
        chunks.append(f"[{i}] {source} (Page {page}):\n{text}")
    return "\n\n---\n\n".join(chunks)


def _dedupe_docs(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate retrieved chunks by chunk_id or (filename, page_number, text)."""
    deduped: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_content: set[tuple[Any, Any, Any]] = set()
    for item in docs:
        chunk_id = str(item.get("chunk_id") or "").strip()
        content_key = (item.get("filename"), item.get("page_number"), item.get("text"))
        if (chunk_id and chunk_id in seen_ids) or content_key in seen_content:
            continue
        if chunk_id:
            seen_ids.add(chunk_id)
        seen_content.add(content_key)
        deduped.append(dict(item))
    return deduped


def _route_after_initial(state: RAGState) -> str:
    """Short-circuit directly to rewrite_question when initial retrieval yields 0 docs."""
    if len(state.get("docs") or []) == 0:
        return "rewrite_question"
    return "grade_documents"


async def retrieve_initial(state: RAGState) -> dict[str, Any]:
    query = state["question"]
    _emit_step("🔍", "正在检索知识库...", f"查询: {query[:50]}")
    retrieved = await _aretrieve_documents(
        query,
        top_k=TOP_K,
        collection_name=state["collection_name"],
    )
    results = retrieved.get("docs", [])
    # 0-result short-circuit: route directly to rewrite_question without calling grader LLM
    if not results:
        _emit_step("⚠️", "初始检索无结果，直接重写查询")
        return {
            "query": query,
            "route": "rewrite_question",
            "docs": [],
            "context": "",
            "rag_trace": {
                "tool_used": True,
                "tool_name": "search_knowledge_base",
                "query": query,
                "expanded_query": query,
                "retrieval_stage": "initial",
                "retrieved_chunks": [],
                "initial_retrieved_chunks": [],
                "rewrite_needed": True,
            },
        }

    retrieve_meta = retrieved.get("meta", {})
    context = _format_docs(results)
    _emit_step(
        "🧱",
        "三级分块检索",
        (
            f"叶子层 L{retrieve_meta.get('leaf_retrieve_level', 3)} 召回，"
            f"候选 {retrieve_meta.get('candidate_k', 0)}"
        ),
    )
    _emit_step(
        "🧩",
        "Auto-merging 合并",
        (
            f"启用: {bool(retrieve_meta.get('auto_merge_enabled'))}，"
            f"应用: {bool(retrieve_meta.get('auto_merge_applied'))}，"
            f"替换片段: {retrieve_meta.get('auto_merge_replaced_chunks', 0)}"
        ),
    )
    _emit_step(
        "✅",
        f"检索完成，找到 {len(results)} 个片段",
        f"模式: {retrieve_meta.get('retrieval_mode', 'hybrid')}",
    )
    rag_trace = {
        "tool_used": True,
        "tool_name": "search_knowledge_base",
        "query": query,
        "expanded_query": query,
        "retrieved_chunks": results,
        "initial_retrieved_chunks": results,
        "retrieval_stage": "initial",
        "rerank_enabled": retrieve_meta.get("rerank_enabled"),
        "rerank_applied": retrieve_meta.get("rerank_applied"),
        "rerank_model": retrieve_meta.get("rerank_model"),
        "rerank_endpoint": retrieve_meta.get("rerank_endpoint"),
        "rerank_error": retrieve_meta.get("rerank_error"),
        "retrieval_mode": retrieve_meta.get("retrieval_mode"),
        "candidate_k": retrieve_meta.get("candidate_k"),
        "leaf_retrieve_level": retrieve_meta.get("leaf_retrieve_level"),
        "auto_merge_enabled": retrieve_meta.get("auto_merge_enabled"),
        "auto_merge_applied": retrieve_meta.get("auto_merge_applied"),
        "auto_merge_threshold": retrieve_meta.get("auto_merge_threshold"),
        "auto_merge_replaced_chunks": retrieve_meta.get("auto_merge_replaced_chunks"),
        "auto_merge_steps": retrieve_meta.get("auto_merge_steps"),
    }
    return {
        "query": query,
        "docs": results,
        "context": context,
        "rag_trace": rag_trace,
    }


async def grade_documents_node(state: RAGState) -> dict[str, Any]:
    grader = _get_grader_model()
    _emit_step("📊", "正在评估文档相关性...")
    if not grader:
        grade_update = {
            "grade_score": "unknown",
            "grade_route": "rewrite_question",
            "rewrite_needed": True,
        }
        rag_trace = dict(state.get("rag_trace") or {})
        rag_trace.update(grade_update)
        return {"route": "rewrite_question", "rag_trace": rag_trace}

    question = state["question"]
    context = state.get("context", "")
    prompt = GRADE_PROMPT.format(question=question, context=context)
    response = await grader.with_structured_output(GradeDocuments).ainvoke(
        [{"role": "user", "content": prompt}]
    )
    score = (response.binary_score or "").strip().lower()
    route = "generate_answer" if score == "yes" else "rewrite_question"
    if route == "generate_answer":
        _emit_step("✅", "文档相关性评估通过", f"评分: {score}")
    else:
        _emit_step("⚠️", "文档相关性不足，将重写查询", f"评分: {score}")
    grade_update = {
        "grade_score": score,
        "grade_route": route,
        "rewrite_needed": route == "rewrite_question",
    }
    rag_trace = dict(state.get("rag_trace") or {})
    rag_trace.update(grade_update)
    return {"route": route, "rag_trace": rag_trace}


async def rewrite_question_node(state: RAGState) -> dict[str, Any]:
    question = state["question"]
    _emit_step("✏️", "正在重写查询...")
    router = _get_router_model()
    strategy = "step_back"
    if router:
        prompt = (
            "请根据用户问题选择最合适的查询扩展策略，仅输出策略名。\n"
            "- step_back：包含具体名称、日期、代码等细节，需要先理解通用概念的问题。\n"
            "- hyde：模糊、概念性、需要解释或定义的问题。\n"
            "- complex：多步骤、需要分解或综合多种信息的复杂问题。\n"
            f"用户问题：{question}"
        )
        try:
            decision = await router.with_structured_output(RewriteStrategy).ainvoke(
                [{"role": "user", "content": prompt}]
            )
            strategy = decision.strategy
        except Exception:
            strategy = "step_back"

    expanded_query = question
    step_back_question = ""
    step_back_answer = ""
    hypothetical_doc = ""

    if strategy == "complex":
        _emit_step("🧠", f"使用策略: {strategy}", "并行生成退步问题与 HyDE 假设文档")
        step_back, hypothetical_doc = await asyncio.gather(
            _astep_back_expand(question),
            _agenerate_hypothetical_document(question),
        )
        step_back_question = step_back.get("step_back_question", "")
        step_back_answer = step_back.get("step_back_answer", "")
        expanded_query = step_back.get("expanded_query", question)
    elif strategy == "step_back":
        _emit_step("🧠", f"使用策略: {strategy}", "生成退步问题")
        step_back = await _astep_back_expand(question)
        step_back_question = step_back.get("step_back_question", "")
        step_back_answer = step_back.get("step_back_answer", "")
        expanded_query = step_back.get("expanded_query", question)
    elif strategy == "hyde":
        _emit_step("📝", "HyDE 假设性文档生成中...")
        hypothetical_doc = await _agenerate_hypothetical_document(question)

    rag_trace = dict(state.get("rag_trace") or {})
    rag_trace.update(
        {
            "rewrite_strategy": strategy,
            "rewrite_query": expanded_query,
        }
    )

    return {
        "expansion_type": strategy,
        "expanded_query": expanded_query,
        "step_back_question": step_back_question,
        "step_back_answer": step_back_answer,
        "hypothetical_doc": hypothetical_doc,
        "rag_trace": rag_trace,
    }


async def retrieve_expanded(state: RAGState) -> dict[str, Any]:
    strategy = state.get("expansion_type") or "step_back"
    _emit_step("🔄", "使用扩展查询重新检索...", f"策略: {strategy}")

    collection_name = state["collection_name"]
    original_question = state["question"]

    async def _run_hyde_path() -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
        hypothetical_doc = state.get("hypothetical_doc") or await _agenerate_hypothetical_document(
            original_question
        )
        retrieved = await _aretrieve_documents(
            hypothetical_doc or original_question,
            top_k=TOP_K,
            collection_name=collection_name,
        )
        meta = retrieved.get("meta", {})
        _emit_step(
            "🧱",
            "HyDE 三级检索",
            (
                f"L{meta.get('leaf_retrieve_level', 3)} 召回，"
                f"候选 {meta.get('candidate_k', 0)}，"
                f"合并替换 {meta.get('auto_merge_replaced_chunks', 0)}"
            ),
        )
        return "hyde", retrieved.get("docs", []), meta

    async def _run_stepback_path() -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
        expanded_query = state.get("expanded_query") or original_question
        retrieved = await _aretrieve_documents(
            expanded_query,
            top_k=TOP_K,
            collection_name=collection_name,
        )
        meta = retrieved.get("meta", {})
        _emit_step(
            "🧱",
            "Step-back 三级检索",
            (
                f"L{meta.get('leaf_retrieve_level', 3)} 召回，"
                f"候选 {meta.get('candidate_k', 0)}，"
                f"合并替换 {meta.get('auto_merge_replaced_chunks', 0)}"
            ),
        )
        return "step_back", retrieved.get("docs", []), meta

    if strategy == "complex":
        path_outputs = list(await asyncio.gather(_run_hyde_path(), _run_stepback_path()))
    elif strategy == "hyde":
        path_outputs = [await _run_hyde_path()]
    else:
        path_outputs = [await _run_stepback_path()]

    results: list[dict[str, Any]] = []
    rerank_applied_any = False
    rerank_enabled_any = False
    rerank_model = None
    rerank_endpoint = None
    rerank_errors: list[str] = []
    retrieval_mode = None
    candidate_k = None
    leaf_retrieve_level = None
    auto_merge_enabled = None
    auto_merge_applied = False
    auto_merge_threshold = None
    auto_merge_replaced_chunks = 0
    auto_merge_steps = 0

    for path_name, path_docs, meta in path_outputs:
        results.extend(path_docs)
        rerank_applied_any = rerank_applied_any or bool(meta.get("rerank_applied"))
        rerank_enabled_any = rerank_enabled_any or bool(meta.get("rerank_enabled"))
        rerank_model = rerank_model or meta.get("rerank_model")
        rerank_endpoint = rerank_endpoint or meta.get("rerank_endpoint")
        if meta.get("rerank_error"):
            rerank_errors.append(f"{path_name}:{meta.get('rerank_error')}")
        retrieval_mode = retrieval_mode or meta.get("retrieval_mode")
        candidate_k = candidate_k or meta.get("candidate_k")
        leaf_retrieve_level = leaf_retrieve_level or meta.get("leaf_retrieve_level")
        auto_merge_enabled = (
            auto_merge_enabled if auto_merge_enabled is not None else meta.get("auto_merge_enabled")
        )
        auto_merge_applied = auto_merge_applied or bool(meta.get("auto_merge_applied"))
        auto_merge_threshold = auto_merge_threshold or meta.get("auto_merge_threshold")
        auto_merge_replaced_chunks += int(meta.get("auto_merge_replaced_chunks") or 0)
        auto_merge_steps += int(meta.get("auto_merge_steps") or 0)

    deduped = _dedupe_docs(results)
    for idx, item in enumerate(deduped, 1):
        item["rrf_rank"] = idx

    unified_rerank_applied = False
    if len(path_outputs) > 1 and deduped:
        reranked_docs, unified_meta = await _arerank_documents(
            query=original_question,
            docs=deduped,
            top_k=TOP_K,
        )
        final_docs = reranked_docs[:TOP_K]
        unified_rerank_applied = True
        rerank_enabled_any = rerank_enabled_any or bool(unified_meta.get("rerank_enabled"))
        rerank_applied_any = rerank_applied_any or bool(unified_meta.get("rerank_applied"))
        rerank_model = unified_meta.get("rerank_model") or rerank_model
        rerank_endpoint = unified_meta.get("rerank_endpoint") or rerank_endpoint
        if unified_meta.get("rerank_error"):
            rerank_errors.append(f"unified:{unified_meta.get('rerank_error')}")
        _emit_step(
            "🎯",
            "多路召回统一精排",
            f"去重候选 {len(deduped)} -> Top {len(final_docs)}",
        )
    else:
        final_docs = deduped[:TOP_K]

    context = _format_docs(final_docs)
    _emit_step("✅", f"扩展检索完成，共 {len(final_docs)} 个片段")
    rag_trace = dict(state.get("rag_trace") or {})
    rag_trace.update(
        {
            "expanded_query": state.get("expanded_query") or original_question,
            "step_back_question": state.get("step_back_question", ""),
            "step_back_answer": state.get("step_back_answer", ""),
            "hypothetical_doc": state.get("hypothetical_doc", ""),
            "expansion_type": strategy,
            "retrieved_chunks": final_docs,
            "expanded_retrieved_chunks": final_docs,
            "retrieval_stage": "expanded",
            "unified_rerank_applied": unified_rerank_applied,
            "rerank_enabled": rerank_enabled_any,
            "rerank_applied": rerank_applied_any,
            "rerank_model": rerank_model,
            "rerank_endpoint": rerank_endpoint,
            "rerank_error": "; ".join(rerank_errors) if rerank_errors else None,
            "retrieval_mode": retrieval_mode,
            "candidate_k": candidate_k,
            "leaf_retrieve_level": leaf_retrieve_level,
            "auto_merge_enabled": auto_merge_enabled,
            "auto_merge_applied": auto_merge_applied,
            "auto_merge_threshold": auto_merge_threshold,
            "auto_merge_replaced_chunks": auto_merge_replaced_chunks,
            "auto_merge_steps": auto_merge_steps,
        }
    )
    return {"docs": final_docs, "context": context, "rag_trace": rag_trace}


def build_rag_graph():
    graph = StateGraph(RAGState)
    graph.add_node("retrieve_initial", retrieve_initial)
    graph.add_node("grade_documents", grade_documents_node)
    graph.add_node("rewrite_question", rewrite_question_node)
    graph.add_node("retrieve_expanded", retrieve_expanded)

    graph.set_entry_point("retrieve_initial")
    graph.add_conditional_edges(
        "retrieve_initial",
        _route_after_initial,
        {
            "rewrite_question": "rewrite_question",
            "grade_documents": "grade_documents",
        },
    )
    graph.add_conditional_edges(
        "grade_documents",
        lambda state: state.get("route"),
        {
            "generate_answer": END,
            "rewrite_question": "rewrite_question",
        },
    )
    graph.add_edge("rewrite_question", "retrieve_expanded")
    graph.add_edge("retrieve_expanded", END)
    return graph.compile()


rag_graph = build_rag_graph()


def _build_initial_state(question: str, *, collection_name: str) -> RAGState:
    return {
        "question": question,
        "query": question,
        "context": "",
        "docs": [],
        "route": None,
        "collection_name": collection_name,
        "expansion_type": None,
        "expanded_query": None,
        "step_back_question": None,
        "step_back_answer": None,
        "hypothetical_doc": None,
        "rag_trace": None,
    }


async def arun_rag_graph(
    question: str,
    *,
    collection_name: str,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the self-reflective RAG graph asynchronously."""
    initial_state = _build_initial_state(question, collection_name=collection_name)
    if config is not None:
        return await rag_graph.ainvoke(initial_state, config=config)
    return await rag_graph.ainvoke(initial_state)


def run_rag_graph(question: str, *, collection_name: str) -> dict[str, Any]:
    """Synchronous wrapper around arun_rag_graph for legacy callers."""
    coro = arun_rag_graph(question, collection_name=collection_name)
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result()
