"""Build LangGraph StateGraph — Track A literature research agent."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, StateGraph

from agent.config import CHECKPOINT_DB, MAX_GRAPH_STEPS
from agent.llm import get_chat_model
from agent.mcp_tools import load_mcp_tools
from agent.nodes import (
    extract_facts_node,
    human_review_node,
    make_plan_node,
    make_prepare_answer_node,
    make_research_node,
    make_tool_node,
    route_after_research,
    route_after_validate,
    validate_node,
)
from agent.run_logger import wrap_node
from agent.state import AgentState

_checkpointer: AsyncSqliteSaver | None = None
_checkpointer_cm = None


async def get_checkpointer() -> AsyncSqliteSaver:
    """Persistent async SQLite checkpointer (required for ainvoke + MCP tools)."""
    global _checkpointer, _checkpointer_cm
    if _checkpointer is None:
        CHECKPOINT_DB.parent.mkdir(parents=True, exist_ok=True)
        _checkpointer_cm = AsyncSqliteSaver.from_conn_string(str(CHECKPOINT_DB))
        _checkpointer = await _checkpointer_cm.__aenter__()
        await _checkpointer.setup()
    return _checkpointer


def build_graph(checkpointer=None, tools=None, llm=None):
    """Build compiled graph. Pass `llm` for tests; `tools` to skip MCP discovery."""
    if llm is None:
        llm = get_chat_model()
    if tools is None:
        raise ValueError(
            "tools must be provided — use await load_mcp_tools() or build_graph_async()"
        )

    llm_with_tools = llm.bind_tools(tools) if tools else llm

    graph = StateGraph(AgentState)

    graph.add_node("plan", wrap_node("plan", make_plan_node(llm)))
    graph.add_node("research", wrap_node("research", make_research_node(llm_with_tools)))
    graph.add_node("tools", wrap_node("tools", make_tool_node(tools)))
    graph.add_node("extract_facts", wrap_node("extract_facts", extract_facts_node))
    graph.add_node("validate", wrap_node("validate", validate_node))
    graph.add_node("human_review", wrap_node("human_review", human_review_node))
    graph.add_node("prepare_answer", wrap_node("prepare_answer", make_prepare_answer_node(llm)))

    graph.set_entry_point("plan")
    graph.add_edge("plan", "research")

    graph.add_conditional_edges(
        "research",
        route_after_research,
        {"tools": "tools", "validate": "validate"},
    )
    graph.add_edge("tools", "extract_facts")
    graph.add_edge("extract_facts", "research")

    graph.add_conditional_edges(
        "validate",
        route_after_validate,
        {
            "research": "research",
            "human_review": "human_review",
            "prepare_answer": "prepare_answer",
        },
    )
    graph.add_edge("human_review", "prepare_answer")
    graph.add_edge("prepare_answer", END)

    if checkpointer is None:
        raise ValueError(
            "checkpointer required for async agent — use await get_checkpointer() "
            "or pass MemorySaver() in tests"
        )

    compiled = graph.compile(
        checkpointer=checkpointer,
        interrupt_before=["human_review"],
    )
    return compiled, tools


async def build_graph_async(tools=None, llm=None):
    """Build graph with default AsyncSqliteSaver (CLI / run_research)."""
    cp = await get_checkpointer()
    if tools is None:
        tools = await load_mcp_tools()
    return build_graph(checkpointer=cp, tools=tools, llm=llm)


def run_research(question: str, thread_id: str = "demo-1") -> dict:
    import asyncio

    async def _run() -> dict:
        app, _ = await build_graph_async()
        config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": MAX_GRAPH_STEPS,
        }
        initial: AgentState = {
            "research_question": question,
            "messages": [],
            "facts": [],
            "validated_ids": [],
            "tool_calls_count": 0,
            "step_count": 0,
            "phase": "plan",
        }
        return await app.ainvoke(initial, config=config)

    return asyncio.run(_run())
