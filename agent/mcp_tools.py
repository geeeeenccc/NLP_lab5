"""Discover MCP tools at startup (not hardcoded at import time)."""

from __future__ import annotations

import logging
import sys
from typing import Any

from agent.config import LAB5_ROOT, MCP_FETCH_ENABLED, RESEARCH_MCP_SCRIPT

log = logging.getLogger(__name__)


def build_mcp_client_config(include_fetch: bool = True) -> dict[str, dict[str, Any]]:
    """MCP server config for MultiServerMCPClient."""
    py = sys.executable
    cfg: dict[str, dict[str, Any]] = {
        "research": {
            "command": py,
            "args": [str(RESEARCH_MCP_SCRIPT)],
            "transport": "stdio",
            "cwd": str(LAB5_ROOT),
        },
    }
    if include_fetch and MCP_FETCH_ENABLED:
        # Official fetch server (Python) — npm @modelcontextprotocol/server-fetch is deprecated
        cfg["fetch"] = {
            "command": py,
            "args": ["-m", "mcp_server_fetch"],
            "transport": "stdio",
            "env": {"PYTHONIOENCODING": "utf-8"},
        }
    return cfg


async def load_tools_from_config(cfg: dict[str, dict[str, Any]] | None = None) -> list:
    """Load LangChain tools from an MCP client config dict."""
    if cfg is None:
        cfg = build_mcp_client_config(include_fetch=True)
    return await _load_from_config(cfg)


async def _load_from_config(cfg: dict[str, dict[str, Any]]) -> list:
    from langchain_mcp_adapters.client import MultiServerMCPClient

    client = MultiServerMCPClient(cfg)
    return await client.get_tools()


async def load_mcp_tools() -> list:
    """
    Connect to MCP servers and return LangChain StructuredTools.
    Research server is required; fetch is optional (falls back if unavailable).
    """
    cfg = build_mcp_client_config(include_fetch=True)
    try:
        return await _load_from_config(cfg)
    except Exception as e:
        if "fetch" not in cfg:
            raise
        log.warning("Fetch MCP unavailable (%s); using research server only.", e)
        return await _load_from_config(build_mcp_client_config(include_fetch=False))


def load_mcp_tools_sync() -> list:
    """Sync wrapper for CLI --list-tools only (not inside a running event loop)."""
    import asyncio

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(load_mcp_tools())
    raise RuntimeError(
        "load_mcp_tools_sync() called inside async code — use: await load_mcp_tools()"
    )
