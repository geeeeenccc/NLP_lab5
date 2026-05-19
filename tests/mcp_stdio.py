"""Sync helpers to call research MCP over stdio (one subprocess per call)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any, AsyncIterator

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from tests.helpers import parse_mcp_json


async def _session(lab5_root: Path) -> AsyncIterator[ClientSession]:
    server_script = lab5_root / "research_mcp" / "research_server" / "server.py"
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(server_script)],
        cwd=str(lab5_root),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


async def call_tool_async(lab5_root: Path, name: str, arguments: dict[str, Any]) -> dict:
    async for session in _session(lab5_root):
        result = await session.call_tool(name, arguments=arguments)
        return parse_mcp_json(result)
    raise RuntimeError("MCP session failed")


def call_tool(lab5_root: Path, name: str, arguments: dict[str, Any]) -> dict:
    return asyncio.run(call_tool_async(lab5_root, name, arguments))


async def list_tool_names_async(lab5_root: Path) -> list[str]:
    async for session in _session(lab5_root):
        tools = await session.list_tools()
        return [t.name for t in tools.tools]
    return []


def list_tool_names(lab5_root: Path) -> list[str]:
    return asyncio.run(list_tool_names_async(lab5_root))
