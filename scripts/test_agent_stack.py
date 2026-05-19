#!/usr/bin/env py
"""Smoke tests for agent stack (no LLM inference)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

LAB5 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB5))


def test_mcp_tools() -> None:
    # Full MCP stdio test: py -m agent --list-tools  (can take ~30s)
    from agent.mcp_tools import build_mcp_client_config

    cfg = build_mcp_client_config(include_fetch=False)
    assert "research" in cfg and "arxiv" in str(cfg["research"]["args"][0])
    print("PASS mcp config (run: py -m agent --list-tools for live MCP)")


def test_state_and_nodes() -> None:
    from agent.nodes import route_after_research, route_after_validate
    from agent.state import AgentState

    s: AgentState = {"messages": [], "tool_calls_count": 0}
    assert route_after_research(s) == "validate"
    print("PASS nodes routers")


def test_graph_compile() -> None:
    if not os.getenv("OPENAI_BASE_URL"):
        print("SKIP graph compile (set OPENAI_BASE_URL for full test)")
        return
    from agent.graph import build_graph

    app, tools = build_graph()
    assert app is not None
    print(f"PASS graph compile ({len(tools)} tools)")


def main() -> None:
    test_mcp_tools()
    test_state_and_nodes()
    test_graph_compile()
    print("\nAll agent smoke tests done.")


if __name__ == "__main__":
    main()
