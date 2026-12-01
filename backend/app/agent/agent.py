"""Concurrency-safe LangGraph Agent with native streaming and optional MCP tools."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import AsyncGenerator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage

from app.agent.mcp_client import load_mcp_tools
from app.agent.storage import storage
from app.agent.tools import create_search_knowledge_tool, get_current_weather
from app.core.config import get_settings

_model: Any = None
_model_lock = threading.Lock()

_agents: dict[str, Any] = {}
_agents_lock = threading.Lock()


def _get_model() -> Any:
    """Lazily initialize the chat model singleton using typed Settings."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                settings = get_settings()
                _model = init_chat_model(
                    model=settings.model,
                    model_provider="openai",
                    api_key=settings.ark_api_key,
                    base_url=settings.base_url,
                    temperature=0.3,
                    stream_usage=True,
                )
    return _model


def _build_system_prompt(enable_rag: bool) -> str:
    if enable_rag:
        return (
            "You are 菲比, a warm and enthusiastic cat bot powered by Ark API. "
            "You have two tools:\n"
            "- get_current_weather: for weather queries.\n"
            "- search_knowledge_base: for searching the user's uploaded documents.\n\n"
            "CRITICAL RULES:\n"
            "1. Always call search_knowledge_base first for ANY question.\n"
            "2. If the search returns documents: answer based on them. Do NOT say '文档中未找到'.\n"
            "3. Only if the search returns zero documents or 'No relevant documents found', "
            "reply: '文档中未找到相关内容，以下是我基于自身知识的回答：' then answer from your own knowledge.\n"
            "4. At most one search_knowledge_base call per turn.\n"
            "5. After receiving search results, give the final answer immediately — no more tools."
        )
    return (
        "You are 菲比, a warm and enthusiastic cat bot powered by Ark API. "
        "Chat naturally with users — answer questions, tell jokes, write code, give opinions. "
        "You have one tool:\n"
        "- get_current_weather: for weather queries.\n"
        "You do NOT have access to document search right now. "
        "Answer all non-weather questions using your own knowledge and personality."
    )


def get_agent_for_collection(
    collection_name: str,
    enable_rag: bool = False,
    *,
    extra_tools: list[Any] | None = None,
) -> Any:
    """按 collection_name + rag 开关获取或创建 Agent 实例。"""
    mcp_sig = (get_settings().mcp_servers_json or "").strip() if extra_tools is None else f"custom:{len(extra_tools)}"
    cache_key = f"{collection_name}:rag={enable_rag}:mcp={hash(mcp_sig)}"
    if cache_key not in _agents:
        with _agents_lock:
            if cache_key not in _agents:
                tools: list[Any] = [get_current_weather]
                if enable_rag:
                    tools.append(create_search_knowledge_tool(collection_name))
                if extra_tools:
                    tools.extend(extra_tools)
                _agents[cache_key] = create_agent(
                    model=_get_model(),
                    tools=tools,
                    system_prompt=_build_system_prompt(enable_rag),
                )
    return _agents[cache_key]


async def aget_agent_for_collection(collection_name: str, enable_rag: bool = False) -> Any:
    """Async variant that also loads configured MCP tools when `settings.mcp_servers_json` is set."""
    mcp_config = (get_settings().mcp_servers_json or "").strip()
    cache_key = f"{collection_name}:rag={enable_rag}:mcp={hash(mcp_config)}"
    if cache_key in _agents:
        return _agents[cache_key]

    mcp_tools = await load_mcp_tools() if mcp_config else []
    with _agents_lock:
        if cache_key not in _agents:
            tools: list[Any] = [get_current_weather]
            if enable_rag:
                tools.append(create_search_knowledge_tool(collection_name))
            if mcp_tools:
                tools.extend(mcp_tools)
            _agents[cache_key] = create_agent(
                model=_get_model(),
                tools=tools,
                system_prompt=_build_system_prompt(enable_rag),
            )
    return _agents[cache_key]


def _build_summary_prompt(messages: list[Any]) -> str:
    old_conversation = "\n".join(
        f"{'用户' if msg.type == 'human' else 'AI'}: {msg.content}"
        for msg in messages
    )
    return (
        "请总结以下对话的关键信息：\n\n"
        f"{old_conversation}\n"
        "总结（包含用户信息、重要事实、待办事项）："
    )


def summarize_old_messages(model: Any, messages: list[Any]) -> str:
    """将旧消息总结为摘要（同步版本）。"""
    target_model = model or _get_model()
    summary = target_model.invoke(_build_summary_prompt(messages)).content
    return str(summary)


async def asummarize_old_messages(model: Any, messages: list[Any]) -> str:
    """将旧消息总结为摘要（异步版本）。"""
    target_model = model or _get_model()
    summary = (await target_model.ainvoke(_build_summary_prompt(messages))).content
    return str(summary)


def _extract_response_content(result: Any) -> str:
    """多路径兜底提取 Agent 最终文本响应，兼容不同 LangChain/LangGraph 返回结构。"""
    if isinstance(result, dict):
        if "output" in result:
            return str(result["output"])
        if "messages" in result and result["messages"]:
            msg = result["messages"][-1]
            return str(getattr(msg, "content", str(msg)))
        return str(result)
    if hasattr(result, "content"):
        return str(result.content)
    return str(result)


def _extract_chunk_text(msg: AIMessageChunk) -> str:
    if isinstance(msg.content, str):
        return msg.content
    if isinstance(msg.content, list):
        parts: list[str] = []
        for block in msg.content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return ""


async def _prepare_turn_messages(
    user_id: str,
    session_id: str,
    user_text: str,
) -> tuple[list[Any], bool, list[dict[str, Any] | None]]:
    """Load session history (offloaded to thread) and compact if >50 messages."""
    records = await asyncio.to_thread(storage.get_session_messages, user_id, session_id)
    messages = storage._to_langchain_messages(records)

    compacted = False
    retained_extras: list[dict[str, Any] | None] = []
    if len(messages) > 50:
        summary = await asummarize_old_messages(_get_model(), messages[:40])
        compacted = True
        retained_extras = [None] + [{"rag_trace": r.get("rag_trace")} for r in records[40:]]
        messages = [SystemMessage(content=f"之前的对话摘要：\n{summary}")] + messages[40:]

    messages.append(HumanMessage(content=user_text))
    return messages, compacted, retained_extras


async def _persist_turn(
    user_id: str,
    session_id: str,
    user_text: str,
    ai_text: str,
    rag_trace: dict[str, Any] | None,
    *,
    messages: list[Any],
    compacted: bool,
    retained_extras: list[dict[str, Any] | None],
) -> None:
    """Persist turn without wiping historical rag_trace."""
    if compacted:
        messages.append(AIMessage(content=ai_text))
        extra_message_data = retained_extras + [None, {"rag_trace": rag_trace}]
        await asyncio.to_thread(
            storage.save,
            user_id,
            session_id,
            messages,
            extra_message_data=extra_message_data,
        )
    else:
        await asyncio.to_thread(
            storage.append_turn,
            user_id,
            session_id,
            user_text,
            ai_text,
            rag_trace=rag_trace,
        )


async def achat_with_agent(
    user_text: str,
    user_id: str = "default_user",
    session_id: str = "default_session",
    *,
    collection_name: str = "default",
    enable_rag: bool = False,
) -> dict[str, Any]:
    """异步使用 Agent 处理用户消息并返回响应（并发安全）。"""
    rag_runtime: dict[str, Any] = {"tool_calls": 0, "rag_trace": None}
    messages, compacted, retained_extras = await _prepare_turn_messages(user_id, session_id, user_text)
    agent = await aget_agent_for_collection(collection_name, enable_rag=enable_rag)

    result = await agent.ainvoke(
        {"messages": messages},
        config={
            "recursion_limit": 8,
            "configurable": {"rag_runtime": rag_runtime},
        },
    )

    response_content = _extract_response_content(result)
    rag_trace = rag_runtime.get("rag_trace")

    await _persist_turn(
        user_id,
        session_id,
        user_text,
        response_content,
        rag_trace,
        messages=messages,
        compacted=compacted,
        retained_extras=retained_extras,
    )

    return {
        "response": response_content,
        "rag_trace": rag_trace,
    }


def chat_with_agent(
    user_text: str,
    user_id: str = "default_user",
    session_id: str = "default_session",
    *,
    collection_name: str = "default",
    enable_rag: bool = False,
) -> dict[str, Any]:
    """同步兼容包装：内部委托给并发安全的 `achat_with_agent`。"""
    coro = achat_with_agent(
        user_text,
        user_id=user_id,
        session_id=session_id,
        collection_name=collection_name,
        enable_rag=enable_rag,
    )
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result()


async def chat_with_agent_stream(
    user_text: str,
    user_id: str = "default_user",
    session_id: str = "default_session",
    *,
    collection_name: str = "default",
    enable_rag: bool = False,
) -> AsyncGenerator[str, None]:
    """使用 LangGraph 原生多模式流式输出 (`messages` + `custom`)，零全局状态。"""
    rag_runtime: dict[str, Any] = {"tool_calls": 0, "rag_trace": None}
    messages, compacted, retained_extras = await _prepare_turn_messages(user_id, session_id, user_text)
    agent = await aget_agent_for_collection(collection_name, enable_rag=enable_rag)

    full_response = ""
    try:
        async for stream_item in agent.astream(
            {"messages": messages},
            stream_mode=["messages", "custom"],
            subgraphs=True,
            config={
                "recursion_limit": 8,
                "configurable": {"rag_runtime": rag_runtime},
            },
        ):
            if isinstance(stream_item, tuple) and len(stream_item) == 3:
                namespace, mode, payload = stream_item
            elif isinstance(stream_item, tuple) and len(stream_item) == 2:
                namespace, mode, payload = (), stream_item[0], stream_item[1]
            else:
                continue

            if mode == "custom":
                if isinstance(payload, dict):
                    if payload.get("type") == "rag_step":
                        event = payload
                    else:
                        event = {"type": "rag_step", "step": payload}
                    yield f"data: {json.dumps(event)}\n\n"
                continue

            if mode == "messages":
                # Skip internal subgraph LLM tokens (e.g. RAG grader/router structured output)
                if namespace:
                    continue
                msg = payload[0] if isinstance(payload, tuple) and payload else payload
                if not isinstance(msg, AIMessageChunk):
                    continue
                if getattr(msg, "tool_call_chunks", None):
                    continue

                content = _extract_chunk_text(msg)
                if content:
                    full_response += content
                    yield f"data: {json.dumps({'type': 'content', 'content': content})}\n\n"
    except (GeneratorExit, asyncio.CancelledError):
        raise
    except Exception as exc:
        yield f"data: {json.dumps({'type': 'error', 'content': str(exc)})}\n\n"

    rag_trace = rag_runtime.get("rag_trace")
    if rag_trace:
        yield f"data: {json.dumps({'type': 'trace', 'rag_trace': rag_trace})}\n\n"

    yield "data: [DONE]\n\n"

    await _persist_turn(
        user_id,
        session_id,
        user_text,
        full_response,
        rag_trace,
        messages=messages,
        compacted=compacted,
        retained_extras=retained_extras,
    )
