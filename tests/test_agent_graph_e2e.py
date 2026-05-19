"""E2E agent graph test — scripted LLM + real MCP tools (cached arXiv)."""

from __future__ import annotations

import asyncio
import os

import pytest
from langchain_core.messages import AIMessage, ToolCall
from langgraph.checkpoint.memory import MemorySaver

from agent.graph import build_graph
from agent.mcp_tools import build_mcp_client_config, load_tools_from_config
from tests.fake_llm import ScriptedChatModel


def _tool_call(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[ToolCall(name=name, args=args, id=call_id)],
    )


def _make_scripted_llm() -> ScriptedChatModel:
    return ScriptedChatModel(
        script=[
            AIMessage(content="1. arxiv_get_paper\n2. validate_citation_ids\n3. synthesize"),
            _tool_call("arxiv_get_paper", {"arxiv_id": "1706.03762"}, "call_1"),
            _tool_call("validate_citation_ids", {"citation_ids": ["1706.03762"]}, "call_2"),
            AIMessage(content="Research complete."),
            AIMessage(
                content="The Transformer paper [arxiv:1706.03762] introduced self-attention."
            ),
        ]
    )


async def _run_graph_e2e() -> dict:
    os.environ["LAB5_MCP_FETCH"] = "0"
    cfg = build_mcp_client_config(include_fetch=False)
    tools = await load_tools_from_config(cfg)
    llm = _make_scripted_llm()
    app, _ = build_graph(checkpointer=MemorySaver(), tools=tools, llm=llm)

    return await app.ainvoke(
        {
            "research_question": "What is the Transformer paper?",
            "messages": [],
            "facts": [],
            "validated_ids": [],
            "tool_calls_count": 0,
            "phase": "plan",
        },
        config={"configurable": {"thread_id": "pytest-e2e-1"}, "recursion_limit": 30},
    )


@pytest.mark.slow
def test_agent_graph_full_run_cached(shared_cache):
    """Full plan → tools → validate → answer without HTTP or real LLM."""
    result = asyncio.run(_run_graph_e2e())

    assert result.get("phase") == "done"
    assert result.get("final_answer")
    answer = result["final_answer"]
    assert "1706.03762" in answer or "Transformer" in answer
    assert len(result.get("facts", [])) >= 1
    assert "1706.03762" in result.get("validated_ids", [])
