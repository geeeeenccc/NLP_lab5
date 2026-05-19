"""Live tests — require OPENAI_BASE_URL (vLLM) and optional network."""

from __future__ import annotations

import os

import pytest

from agent.graph import build_graph


@pytest.mark.live
def test_build_graph_with_real_llm():
    if not os.getenv("OPENAI_BASE_URL"):
        pytest.skip("Set OPENAI_BASE_URL (e.g. http://localhost:8000/v1)")
    os.environ["LAB5_MCP_FETCH"] = "0"
    app, tools = build_graph()
    assert app is not None
    assert len(tools) >= 8


@pytest.mark.live
@pytest.mark.slow
def test_one_shot_research_smoke():
    """Single real LLM + MCP run — expensive; run manually."""
    if not os.getenv("OPENAI_BASE_URL"):
        pytest.skip("Set OPENAI_BASE_URL")
    if os.getenv("LAB5_RUN_LIVE_AGENT") != "1":
        pytest.skip("Set LAB5_RUN_LIVE_AGENT=1 to run full LLM smoke test")

    os.environ["LAB5_MCP_FETCH"] = "0"
    from langgraph.checkpoint.memory import MemorySaver

    app, _ = build_graph(checkpointer=MemorySaver())
    result = app.invoke(
        {
            "research_question": "What is paper arXiv:1706.03762 about?",
            "messages": [],
            "facts": [],
            "validated_ids": [],
            "tool_calls_count": 0,
            "phase": "plan",
        },
        config={"configurable": {"thread_id": "live-smoke-1"}, "recursion_limit": 25},
    )
    assert result.get("final_answer") or result.get("facts")
