"""Normalize LLM tool-call arguments before MCP invocation."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import AIMessage

from agent.state import AgentState

ARXIV_IN_TEXT_RE = re.compile(r"\b(\d{4}\.\d{4,5}(?:v\d+)?)\b", re.I)


def bare_tool_name(name: str) -> str:
    for prefix in ("research_", "fetch_"):
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def coerce_str_list(value: Any) -> list[str]:
    """Turn model output into list[str] (handles JSON strings and scalars)."""
    if value is None:
        return []
    if isinstance(value, list):
        out: list[str] = []
        for x in value:
            if x is None:
                continue
            if isinstance(x, str):
                s = x.strip()
                if s.startswith("["):
                    out.extend(coerce_str_list(s))
                elif s:
                    out.append(s)
            else:
                out.append(str(x))
        return out
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return []
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return coerce_str_list(parsed)
            except json.JSONDecodeError:
                pass
        # comma-separated fallback
        if "," in s and not s.startswith("{"):
            return [p.strip() for p in s.split(",") if p.strip()]
        return [s]
    return [str(value).strip()] if str(value).strip() else []


def normalize_validate_citation_ids_args(args: dict[str, Any]) -> dict[str, Any]:
    """
    MCP tool expects citation_ids: list[str].
    Models often send ids or a JSON string — coerce when possible.
    """
    out = dict(args or {})
    raw = out.get("citation_ids")
    if raw is None or (isinstance(raw, list) and len(raw) == 0):
        if "ids" in out:
            raw = out.pop("ids")
        elif "id" in out:
            raw = out.pop("id")
        elif "citation_id" in out:
            raw = out.pop("citation_id")
    out["citation_ids"] = coerce_str_list(raw)
    # drop confusing aliases so pydantic does not see extra fields
    for alias in ("ids", "id", "citation_id"):
        out.pop(alias, None)
    return out


def normalize_tool_arguments(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    bare = bare_tool_name(tool_name)
    normalized = dict(args or {})
    if bare == "validate_citation_ids":
        return normalize_validate_citation_ids_args(normalized)
    return normalized


def normalize_tool_calls(tool_calls: list[Any]) -> list[dict[str, Any]]:
    fixed: list[dict[str, Any]] = []
    for tc in tool_calls:
        if isinstance(tc, dict):
            name = str(tc.get("name", ""))
            tc_id = tc.get("id", "")
            args = normalize_tool_arguments(name, dict(tc.get("args") or {}))
            fixed.append(
                {
                    "name": name,
                    "args": args,
                    "id": tc_id,
                    "type": tc.get("type", "tool_call"),
                }
            )
        else:
            name = str(getattr(tc, "name", ""))
            args = normalize_tool_arguments(
                name, dict(getattr(tc, "args", None) or {})
            )
            fixed.append(
                {
                    "name": name,
                    "args": args,
                    "id": getattr(tc, "id", ""),
                    "type": "tool_call",
                }
            )
    return fixed


def state_with_normalized_tool_calls(state: AgentState) -> AgentState:
    """Return state copy with last AIMessage tool_calls args normalized."""
    messages = list(state.get("messages", []))
    if not messages:
        return state
    last = messages[-1]
    if not isinstance(last, AIMessage):
        return state
    tool_calls = getattr(last, "tool_calls", None) or []
    if not tool_calls:
        return state
    fixed = normalize_tool_calls(tool_calls)
    new_last = AIMessage(
        content=last.content or "",
        tool_calls=fixed,
        additional_kwargs=getattr(last, "additional_kwargs", None) or {},
    )
    return {**state, "messages": messages[:-1] + [new_last]}
