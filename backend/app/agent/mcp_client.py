"""Dynamic MCP (Model Context Protocol) tool loader via langchain-mcp-adapters."""

from __future__ import annotations

import importlib
import json
import logging

from langchain_core.tools import BaseTool

from app.core.config import get_settings

logger = logging.getLogger(__name__)


async def load_mcp_tools() -> list[BaseTool]:
    """Load tools from configured MCP servers (`settings.mcp_servers_json`).

    Returns an empty list with zero overhead when `mcp_servers_json` is empty,
    and degrades gracefully (logging a warning) if the config is invalid, the
    optional `langchain-mcp-adapters` package is not installed, or any server
    is unreachable.
    """
    raw_config = (get_settings().mcp_servers_json or "").strip()
    if not raw_config:
        return []

    try:
        server_configs = json.loads(raw_config)
    except json.JSONDecodeError as exc:
        logger.warning("Invalid MCP_SERVERS_JSON configuration: %s", exc)
        return []

    if not isinstance(server_configs, dict) or not server_configs:
        logger.warning("MCP_SERVERS_JSON must be a non-empty JSON object mapping server names to configs.")
        return []

    try:
        mcp_module = importlib.import_module("langchain_mcp_adapters.client")
        client_cls = mcp_module.MultiServerMCPClient
    except (ImportError, AttributeError) as exc:
        logger.warning("langchain-mcp-adapters is unavailable; skipping MCP tools: %s", exc)
        return []

    try:
        client = client_cls(server_configs)
        tools = await client.get_tools()
        return list(tools) if tools else []
    except Exception as exc:
        logger.warning("Failed to load tools from MCP servers: %s", exc)
        return []
