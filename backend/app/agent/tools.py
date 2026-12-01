"""Agent tools (concurrency-safe, async-first, zero module-level mutable state)."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from app.core.config import get_settings


@tool
async def get_current_weather(location: str, extensions: str | None = "base") -> str:
    """获取指定城市的实时或预报天气。location 必须是纯城市名（如"佛山""北京"）或行政区划代码（如440600），不要带省前缀。"""
    if not location:
        return "location参数不能为空"
    if extensions not in ("base", "all"):
        return "extensions参数错误，请输入base或all"

    settings = get_settings()
    weather_api = settings.amap_weather_api
    api_key = settings.amap_api_key
    if not weather_api or not api_key:
        return "天气服务未配置（缺少 AMAP_WEATHER_API 或 AMAP_API_KEY）"

    params = {
        "key": api_key,
        "city": location,
        "extensions": extensions,
        "output": "json",
    }

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(weather_api, params=params)
            resp.raise_for_status()
            data = resp.json()

        if data.get("status") != "1":
            return f"查询失败：{data.get('info', '未知错误')}"

        if extensions == "base":
            lives = data.get("lives", [])
            if not lives:
                return f"未查询到 {location} 的天气数据"
            w = lives[0]
            return (
                f"【{w.get('city', location)} 实时天气】\n"
                f"天气状况：{w.get('weather', '未知')}\n"
                f"温度：{w.get('temperature', '未知')}℃\n"
                f"湿度：{w.get('humidity', '未知')}%\n"
                f"风向：{w.get('winddirection', '未知')}\n"
                f"风力：{w.get('windpower', '未知')}级\n"
                f"更新时间：{w.get('reporttime', '未知')}"
            )

        forecasts = data.get("forecasts", [])
        if not forecasts:
            return f"未查询到 {location} 的天气预报数据"
        f0 = forecasts[0]
        out = [
            f"【{f0.get('city', location)} 天气预报】",
            f"更新时间：{f0.get('reporttime', '未知')}",
            "",
        ]
        today = (f0.get("casts") or [])[0] if f0.get("casts") else {}
        out += [
            "今日天气：",
            f"  白天：{today.get('dayweather', '未知')}",
            f"  夜间：{today.get('nightweather', '未知')}",
            f"  气温：{today.get('nighttemp', '未知')}~{today.get('daytemp', '未知')}℃",
        ]
        return "\n".join(out)

    except httpx.TimeoutException:
        return "错误：请求天气服务超时"
    except httpx.HTTPError as e:
        return f"错误：天气服务请求失败 - {e}"
    except Exception as e:
        return f"错误：解析天气数据失败 - {e}"


def create_search_knowledge_tool(collection_name: str):
    """按 collection 创建知识库检索工具（闭包注入 collection_name，通过 RunnableConfig 隔离每请求状态）。"""

    @tool("search_knowledge_base")
    async def search_knowledge_base(query: str, config: RunnableConfig) -> str:
        """Search for information in the knowledge base using hybrid retrieval (dense + sparse vectors)."""
        configurable = (config or {}).get("configurable", {}) if isinstance(config, dict) else {}
        rag_runtime: dict[str, Any] | None = configurable.get("rag_runtime")
        if not isinstance(rag_runtime, dict):
            rag_runtime = {"tool_calls": 0, "rag_trace": None}

        if rag_runtime.get("tool_calls", 0) >= 1:
            return (
                "TOOL_CALL_LIMIT_REACHED: search_knowledge_base has already been called once in this turn. "
                "Use the existing retrieval result and provide the final answer directly."
            )
        rag_runtime["tool_calls"] = rag_runtime.get("tool_calls", 0) + 1

        import app.rag.pipeline as rag_pipeline

        arun_rag_graph = getattr(rag_pipeline, "arun_rag_graph", None)
        if callable(arun_rag_graph):
            rag_result = await arun_rag_graph(
                query,
                collection_name=collection_name,
                config=config,
            )
        else:
            rag_result = await asyncio.to_thread(
                rag_pipeline.run_rag_graph,
                query,
                collection_name=collection_name,
            )

        docs = rag_result.get("docs", []) if isinstance(rag_result, dict) else []
        rag_trace = rag_result.get("rag_trace") if isinstance(rag_result, dict) else None
        if rag_trace:
            rag_runtime["rag_trace"] = rag_trace

        if not docs:
            return "No relevant documents found in the knowledge base."

        formatted = []
        for i, result in enumerate(docs, 1):
            source = result.get("filename", "Unknown")
            page = result.get("page_number", "N/A")
            text = result.get("text", "")
            formatted.append(f"[{i}] {source} (Page {page}):\n{text}")

        return "Retrieved Chunks:\n" + "\n\n---\n\n".join(formatted)

    return search_knowledge_base
