"""Hermetic async tests for Spec 5: Agent Concurrency Safety, Memory Trace Fix & MCP Integration."""

from __future__ import annotations

import asyncio
import json
import sys
import types
from typing import Any

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage
from langchain_core.tools import tool
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel

import app.agent.agent as agent_module
import app.agent.mcp_client as mcp_module
import app.agent.storage as storage_module
import app.agent.tools as tools_module
import app.rag.pipeline as pipeline_module
from app.core.config import get_settings
from app.models import User


class _InMemoryCache:
    """Simple in-memory Redis cache double for hermetic storage tests."""

    def __init__(self) -> None:
        self.store: dict[str, Any] = {}

    def get_json(self, key: str) -> Any:
        return self.store.get(key)

    def set_json(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        self.store[key] = value

    def delete(self, key: str) -> None:
        self.store.pop(key, None)


def test_tools_module_has_no_legacy_global_state():
    """All 4 legacy module-level globals and their getters/setters must be eliminated."""
    forbidden_attrs = (
        "_LAST_RAG_CONTEXT",
        "_KNOWLEDGE_TOOL_CALLS_THIS_TURN",
        "_RAG_STEP_QUEUE",
        "_RAG_STEP_LOOP",
        "_set_last_rag_context",
        "get_last_rag_context",
        "reset_tool_call_guards",
        "set_rag_step_queue",
        "emit_rag_step",
    )
    for attr in forbidden_attrs:
        assert not hasattr(tools_module, attr), f"Legacy global/helper still exists: {attr}"


async def test_concurrent_search_knowledge_base_isolation(monkeypatch: pytest.MonkeyPatch):
    """Two concurrent tool invocations with separate rag_runtime configs must not interfere."""

    async def fake_arun_rag_graph(question: str, *, collection_name: str, config: dict | None = None) -> dict:
        # Force interleaving between concurrent requests
        await asyncio.sleep(0.05)
        return {
            "docs": [
                {
                    "filename": f"{question}.pdf",
                    "page_number": 1,
                    "text": f"Content for {question} in {collection_name}",
                }
            ],
            "rag_trace": {
                "tool_used": True,
                "tool_name": "search_knowledge_base",
                "query": question,
                "collection": collection_name,
            },
        }

    monkeypatch.setattr(pipeline_module, "arun_rag_graph", fake_arun_rag_graph, raising=False)

    search_tool = tools_module.create_search_knowledge_tool("kb_42")
    runtime_a: dict[str, Any] = {"tool_calls": 0, "rag_trace": None}
    runtime_b: dict[str, Any] = {"tool_calls": 0, "rag_trace": None}

    res_a, res_b = await asyncio.gather(
        search_tool.ainvoke(
            {"query": "query-A"},
            config={"configurable": {"rag_runtime": runtime_a}},
        ),
        search_tool.ainvoke(
            {"query": "query-B"},
            config={"configurable": {"rag_runtime": runtime_b}},
        ),
    )

    assert "TOOL_CALL_LIMIT_REACHED" not in res_a
    assert "TOOL_CALL_LIMIT_REACHED" not in res_b
    assert "Content for query-A in kb_42" in res_a
    assert "Content for query-B in kb_42" in res_b

    assert runtime_a["tool_calls"] == 1
    assert runtime_b["tool_calls"] == 1
    assert runtime_a["rag_trace"]["query"] == "query-A"
    assert runtime_b["rag_trace"]["query"] == "query-B"

    # A second call within the SAME request runtime must hit the per-turn guard
    res_a_second = await search_tool.ainvoke(
        {"query": "query-A-again"},
        config={"configurable": {"rag_runtime": runtime_a}},
    )
    assert "TOOL_CALL_LIMIT_REACHED" in res_a_second
    assert runtime_a["rag_trace"]["query"] == "query-A"


def test_storage_append_turn_preserves_historical_rag_trace(monkeypatch: pytest.MonkeyPatch):
    """Multi-turn append_turn on SQLite in-memory preserves turn 1's rag_trace after turn 2."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    mem_cache = _InMemoryCache()
    monkeypatch.setattr(storage_module, "SessionLocal", TestingSessionLocal)
    monkeypatch.setattr(storage_module, "cache", mem_cache)

    with TestingSessionLocal() as db:
        db.add(User(username="alice", password_hash="hashed", role="user"))
        db.commit()

    store = storage_module.ConversationStorage()
    trace_turn_1 = {"tool_used": True, "tool_name": "search_knowledge_base", "query": "first question"}
    trace_turn_2 = {"tool_used": True, "tool_name": "search_knowledge_base", "query": "second question"}

    store.append_turn("alice", "sess_1", "Q1", "A1", rag_trace=trace_turn_1)
    # Warm cache via get_session_messages, then append turn 2
    after_turn_1 = store.get_session_messages("alice", "sess_1")
    assert len(after_turn_1) == 2
    assert after_turn_1[1]["rag_trace"] == trace_turn_1

    store.append_turn("alice", "sess_1", "Q2", "A2", rag_trace=trace_turn_2)

    # Verify cached view preserves turn 1 trace
    cached_msgs = store.get_session_messages("alice", "sess_1")
    assert len(cached_msgs) == 4
    assert cached_msgs[0]["content"] == "Q1"
    assert cached_msgs[0]["rag_trace"] is None
    assert cached_msgs[1]["content"] == "A1"
    assert cached_msgs[1]["rag_trace"] == trace_turn_1
    assert cached_msgs[2]["content"] == "Q2"
    assert cached_msgs[2]["rag_trace"] is None
    assert cached_msgs[3]["content"] == "A2"
    assert cached_msgs[3]["rag_trace"] == trace_turn_2

    # Clear cache and verify database persistence also preserves turn 1 trace
    mem_cache.store.clear()
    db_msgs = store.get_session_messages("alice", "sess_1")
    assert len(db_msgs) == 4
    assert db_msgs[1]["rag_trace"] == trace_turn_1
    assert db_msgs[3]["rag_trace"] == trace_turn_2

    # Verify compaction via save() preserves rag_trace on retained messages
    compacted_msgs = [
        SystemMessage(content="summary"),
        HumanMessage(content="Q2"),
        AIMessage(content="A2"),
    ]
    store.save(
        "alice",
        "sess_1",
        compacted_msgs,
        extra_message_data=[None, None, {"rag_trace": trace_turn_2}],
    )
    mem_cache.store.clear()
    after_compact = store.get_session_messages("alice", "sess_1")
    assert len(after_compact) == 3
    assert after_compact[2]["rag_trace"] == trace_turn_2


async def test_native_streaming_sse_framing_2tuple_and_3tuple(monkeypatch: pytest.MonkeyPatch):
    """Mocking agent.astream with ('messages', ...) and ('custom', ...) yields frontend-compatible SSE lines."""
    expected_trace = {
        "tool_used": True,
        "tool_name": "search_knowledge_base",
        "query": "hello",
    }

    class FakeAgent:
        async def astream(self, inputs, stream_mode=None, subgraphs=False, config=None):
            assert stream_mode == ["messages", "custom"]
            assert subgraphs is True
            rag_runtime = config["configurable"]["rag_runtime"]

            # 2-tuple custom event
            yield (
                "custom",
                {"type": "rag_step", "step": {"icon": "🔍", "label": "正在检索知识库...", "detail": "hello"}},
            )
            # 3-tuple subgraph custom event (should be streamed)
            yield (
                ("tools:search",),
                "custom",
                {"type": "rag_step", "step": {"icon": "✅", "label": "检索完成", "detail": "2 chunks"}},
            )
            # 3-tuple subgraph message event (internal grader token -> MUST be filtered out)
            yield (
                ("tools:search",),
                "messages",
                (AIMessageChunk(content='{"binary_score": "yes"}'), {}),
            )
            # Simulate tool populating per-request rag_trace
            rag_runtime["rag_trace"] = expected_trace

            # 2-tuple & 3-tuple root message chunks (should be streamed)
            yield ("messages", (AIMessageChunk(content="你好"), {}))
            yield ((), "messages", (AIMessageChunk(content="，菲比！"), {}))

    persisted: list[dict[str, Any]] = []

    async def fake_aget_agent(collection_name: str, enable_rag: bool = False):
        return FakeAgent()

    monkeypatch.setattr(agent_module, "aget_agent_for_collection", fake_aget_agent)
    monkeypatch.setattr(agent_module.storage, "get_session_messages", lambda u, s: [])
    monkeypatch.setattr(
        agent_module.storage,
        "append_turn",
        lambda u, s, q, a, rag_trace=None: persisted.append(
            {"user": u, "session": s, "q": q, "a": a, "rag_trace": rag_trace}
        ),
    )

    lines: list[str] = []
    async for line in agent_module.chat_with_agent_stream(
        "hello",
        user_id="alice",
        session_id="sess_stream",
        collection_name="default",
        enable_rag=True,
    ):
        lines.append(line)

    assert lines[-1] == "data: [DONE]\n\n"
    events = [json.loads(line.removeprefix("data: ").strip()) for line in lines[:-1]]

    rag_steps = [e for e in events if e["type"] == "rag_step"]
    contents = [e["content"] for e in events if e["type"] == "content"]
    traces = [e for e in events if e["type"] == "trace"]

    assert len(rag_steps) == 2
    assert rag_steps[0]["step"]["label"] == "正在检索知识库..."
    assert rag_steps[1]["step"]["label"] == "检索完成"
    assert "".join(contents) == "你好，菲比！"
    assert len(traces) == 1
    assert traces[0]["rag_trace"] == expected_trace

    assert len(persisted) == 1
    assert persisted[0]["a"] == "你好，菲比！"
    assert persisted[0]["rag_trace"] == expected_trace


async def test_mcp_client_loader_empty_invalid_and_mocked(monkeypatch: pytest.MonkeyPatch):
    """MCP loader returns [] for empty/invalid config, and returns tools from mocked MultiServerMCPClient."""
    # 1. Empty config -> [] with zero overhead
    monkeypatch.setenv("MCP_SERVERS_JSON", "")
    get_settings.cache_clear()
    assert await mcp_module.load_mcp_tools() == []

    # 2. Invalid JSON -> graceful []
    monkeypatch.setenv("MCP_SERVERS_JSON", "{invalid-json")
    get_settings.cache_clear()
    assert await mcp_module.load_mcp_tools() == []

    # 3. Valid JSON + mocked MultiServerMCPClient -> returns loaded tools
    @tool
    def dummy_mcp_tool(x: str) -> str:
        """Dummy MCP tool."""
        return f"echo:{x}"

    captured_configs: list[dict[str, Any]] = []

    class FakeMultiServerMCPClient:
        def __init__(self, server_configs: dict[str, Any]) -> None:
            captured_configs.append(server_configs)

        async def get_tools(self):
            return [dummy_mcp_tool]

    fake_pkg = types.ModuleType("langchain_mcp_adapters")
    fake_client_mod = types.ModuleType("langchain_mcp_adapters.client")
    fake_client_mod.MultiServerMCPClient = FakeMultiServerMCPClient  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "langchain_mcp_adapters", fake_pkg)
    monkeypatch.setitem(sys.modules, "langchain_mcp_adapters.client", fake_client_mod)

    server_cfg = {"demo": {"transport": "streamable_http", "url": "http://localhost:9000/mcp"}}
    monkeypatch.setenv("MCP_SERVERS_JSON", json.dumps(server_cfg))
    get_settings.cache_clear()

    loaded = await mcp_module.load_mcp_tools()
    assert len(loaded) == 1
    assert loaded[0].name == "dummy_mcp_tool"
    assert captured_configs == [server_cfg]

    # 4. Server unreachable -> graceful []
    class FailingMCPClient:
        def __init__(self, server_configs: dict[str, Any]) -> None:
            pass

        async def get_tools(self):
            raise RuntimeError("connection refused")

    fake_client_mod.MultiServerMCPClient = FailingMCPClient  # type: ignore[attr-defined]
    assert await mcp_module.load_mcp_tools() == []

    # Cleanup settings cache
    monkeypatch.delenv("MCP_SERVERS_JSON", raising=False)
    get_settings.cache_clear()
