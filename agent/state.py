"""Explicit LangGraph state — durable facts separate from message scratchpad."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph.message import add_messages


class PaperFact(TypedDict, total=False):
    paper_id: str
    title: str
    year: str | int | None
    source: str
    snippet: str


class AgentState(TypedDict, total=False):
    # Transient conversation (LLM + tool messages)
    messages: Annotated[list, add_messages]

    # Durable task state
    research_question: str
    plan: str
    facts: Annotated[list[PaperFact], operator.add]
    validated_ids: list[str]
    citation_validation: dict[str, Any]

    # Control
    phase: Literal["plan", "research", "validate", "answer", "done", "error"]
    tool_calls_count: int
    validation_retry_count: int
    step_count: int
    error: str | None
    retriable_error: bool

    # Output
    final_answer: str | None
    awaiting_human: bool  # True after interrupt_before human_review
