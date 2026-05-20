"""LangGraph nodes — plan, tool-calling research, validation, answer."""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.prebuilt import ToolNode

from agent.config import (
    MAX_TOOL_CALLS,
    MAX_VALIDATION_RETRIES,
    REQUIRE_CITATION_VALIDATION,
)
from agent.run_logger import get_run_logger, invoke_llm_logged
from agent.state import AgentState
from agent.tool_args import bare_tool_name, state_with_normalized_tool_calls

log = logging.getLogger("lab5.agent")
DEBUG_GRAPH = os.getenv("LAB5_DEBUG", "").lower() in ("1", "true", "yes")

ARXIV_ID_RE = re.compile(r"\b(\d{4}\.\d{4,5}(?:v\d+)?)\b")
DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\]]+)\b", re.I)

TOOL_ARG_RULES = (
    "CRITICAL tool argument rules (exact parameter names and JSON types):\n"
    "- validate_citation_ids: use parameter name citation_ids ONLY (never ids or id). "
    "Value must be a JSON array of strings, e.g. {\"citation_ids\": [\"1706.03762\"]} "
    "NOT {\"ids\": \"[...]\"} and NOT a string pretending to be a list.\n"
    "- arxiv_get_paper: {\"arxiv_id\": \"1706.03762\"}\n"
    "- semantic_scholar_paper: {\"paper_id\": \"1706.03762\"} or ARXIV:... / DOI:...\n"
    "- semantic_scholar_search: {\"query\": \"topic words\", \"limit\": 10}\n"
    "- semantic_scholar_citations / semantic_scholar_references: {\"paper_id\": \"...\"}\n"
    "If a tool returns an error, read the message, fix arguments, and retry once."
)

PLANNER_SYSTEM = (
    "You are a scientific literature research planner. "
    "The user writes free-form natural language in any language — like chatting with ChatGPT. "
    "There is NO fixed task menu; infer intent yourself (find papers, top-N by citations, "
    "year/topic filters, summarize one paper, compare methods, etc.). "
    "Output a short numbered plan (3-6 steps) listing which tools to use. "
    "Tools: arxiv_search, arxiv_get_paper, semantic_scholar_search (topic + citation ranking), "
    "semantic_scholar_paper, semantic_scholar_citations, semantic_scholar_references, "
    "validate_citation_ids, research_note_save. "
    "For 'most cited' / ranking / broad topics, plan semantic_scholar_search (not arXiv alone). "
    "For one known arXiv id, plan arxiv_get_paper first (not validate_citation_ids alone). "
    + TOOL_ARG_RULES
    + " Do not answer the question yet — only plan."
)

RESEARCH_SYSTEM = (
    "You are a literature research agent. Handle ANY natural-language request about papers. "
    "Never ask the user to pick a task type or submenu. "
    "Use MCP tools only for facts. Never invent arXiv ids, DOIs, or paperIds. "
    "Discovery: semantic_scholar_search for topics, citation counts, and year filters; "
    "arxiv_search for arXiv-specific queries. "
    "Details: arxiv_get_paper, semantic_scholar_paper, semantic_scholar_citations, "
    "semantic_scholar_references (bibliography). "
    "After fetching papers you cite, call validate_citation_ids with citation_ids as a list. "
    "Example: validate_citation_ids(citation_ids=[\"1706.03762\"]). "
    + TOOL_ARG_RULES
    + " When validation is done, reply with a short text summary and NO tool calls."
)

ANSWER_SYSTEM = (
    "Write the final research answer using ONLY facts from the provided JSON. "
    "The user asked in free form — answer their actual intent (list, summary, comparison, etc.). "
    "Include inline citations as [arxiv:ID] or [paperId]. "
    "If facts include citationCount, use it when the user asked for 'most cited' or rankings. "
    "If evidence is insufficient, say so explicitly. Max 200 words unless asked otherwise."
)


def _dbg(msg: str, **kwargs: Any) -> None:
    if DEBUG_GRAPH:
        extra = " ".join(f"{k}={v!r}" for k, v in kwargs.items())
        print(f"[graph] {msg}" + (f" {extra}" if extra else ""))


def _tool_content_to_str(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif hasattr(block, "text"):
                parts.append(str(block.text))
        return "".join(parts)
    return str(content)


def _parse_tool_json(content: Any) -> dict | None:
    try:
        return json.loads(_tool_content_to_str(content))
    except (json.JSONDecodeError, TypeError):
        return None


def _extract_ids_from_text(text: str) -> list[str]:
    ids: list[str] = []
    for m in ARXIV_ID_RE.findall(text):
        ids.append(m)
    for m in DOI_RE.findall(text):
        ids.append(f"DOI:{m}")
    return ids


def _auto_validate_arxiv_ids(
    ids: list[str],
) -> tuple[list[str], list[dict]]:
    """Fallback: verify arXiv ids and return paper facts from cache."""
    from research_mcp.research_server.cache import RequestCache
    from research_mcp.research_server.clients.arxiv import ArxivClient, normalize_arxiv_id

    client = ArxivClient(RequestCache())
    validated: list[str] = []
    new_facts: list[dict] = []
    for cid in ids:
        aid = normalize_arxiv_id(cid.replace("ARXIV:", "").replace("arxiv:", ""))
        if not re.match(r"^\d{4}\.\d{4,5}", aid):
            continue
        try:
            r = client.get_paper(aid)
            if r.get("found"):
                validated.append(aid)
                p = r.get("paper") or {}
                new_facts.append(
                    {
                        "paper_id": p.get("arxiv_id") or aid,
                        "title": p.get("title", ""),
                        "year": p.get("published", p.get("year")),
                        "source": "arxiv",
                        "snippet": (p.get("abstract") or "")[:300],
                    }
                )
        except Exception as e:
            _dbg("auto_validate failed", id=cid, error=str(e))
    return validated, new_facts


def _arxiv_ids_from_question(question: str) -> list[str]:
    return _extract_ids_from_text(question)


def _best_paper_id(p: dict) -> str:
    ext = p.get("externalIds") or {}
    if isinstance(ext, dict):
        for key in ("ArXiv", "arXiv", "ARXIV"):
            if ext.get(key):
                return str(ext[key])
        if ext.get("DOI"):
            return f"DOI:{ext['DOI']}"
    return str(p.get("arxiv_id") or p.get("paperId") or "")


def make_plan_node(llm):
    def plan_node(state: AgentState) -> dict:
        q = state["research_question"]
        resp = invoke_llm_logged(
            llm,
            [
                SystemMessage(content=PLANNER_SYSTEM),
                HumanMessage(content=f"User message:\n{q}"),
            ],
            node="plan",
            call_kind="planner",
        )
        _dbg("plan done")
        return {
            "plan": resp.content if hasattr(resp, "content") else str(resp),
            "phase": "research",
            "messages": [
                SystemMessage(content=RESEARCH_SYSTEM),
                HumanMessage(content=f"User message:\n{q}\n\nPlan:\n{resp.content}"),
            ],
        }

    return plan_node


def make_research_node(llm_with_tools):
    def research_node(state: AgentState) -> dict:
        n_tools = state.get("tool_calls_count", 0)
        if n_tools >= MAX_TOOL_CALLS:
            _dbg("research: tool budget exhausted", count=n_tools)
            rlog = get_run_logger()
            if rlog:
                rlog.log_guardrail(
                    guardrail="tool_call_budget",
                    node="research",
                    detail="Forced exit to validate before invoke",
                )
            return {
                "messages": [
                    AIMessage(content="Tool call budget exhausted. Proceeding to validation.")
                ],
                "phase": "validate",
                "budget_hit": "max_tool_calls",
            }

        retries = state.get("validation_retry_count", 0)
        messages = list(state.get("messages", []))
        if retries > 0:
            messages.append(
                HumanMessage(
                    content=(
                        "Citation validation failed. Call validate_citation_ids for every "
                        "paper id you cited, then stop."
                    )
                )
            )

        response = invoke_llm_logged(
            llm_with_tools, messages, node="research", call_kind="tool_calling"
        )
        tc = getattr(response, "tool_calls", None) or []
        _dbg("research llm", tool_calls=len(tc), names=[t.get("name") for t in tc])

        updates: dict[str, Any] = {"messages": [response]}
        if tc:
            updates["tool_calls_count"] = n_tools + len(tc)
        return updates

    return research_node


def make_tool_node(tools: list):
    inner = ToolNode(tools, handle_tool_errors=True)

    async def tools_node(state: AgentState) -> dict:
        import time

        state = state_with_normalized_tool_calls(state)
        messages = list(state.get("messages", []))
        pending: list[dict[str, Any]] = []
        if messages:
            last = messages[-1]
            if isinstance(last, AIMessage):
                pending = list(getattr(last, "tool_calls", None) or [])

        t0 = time.perf_counter()
        try:
            out = await inner.ainvoke(state)
        except Exception as exc:
            rlog = get_run_logger()
            if rlog:
                for tc in pending:
                    name = tc.get("name", "unknown")
                    server, bare = _tool_server_name(name)
                    rlog.log_tool_call(
                        tool_name=bare,
                        server=server,
                        arguments=tc.get("args") or {},
                        tool_call_id=tc.get("id"),
                        result_content=None,
                        latency_ms=(time.perf_counter() - t0) * 1000,
                        validation_passed=False,
                        validation_error=str(exc),
                        exc=exc,
                    )
                rlog.log_error_recovery(
                    scope="tool_node",
                    exc=exc,
                    retry_policy=None,
                    backoff_s=None,
                    attempt=1,
                    recovered=False,
                )
            raise

        rlog = get_run_logger()
        if rlog:
            new_msgs = out.get("messages", [])
            for msg in new_msgs:
                if not isinstance(msg, ToolMessage):
                    continue
                name = getattr(msg, "name", "") or "unknown"
                server, bare = _tool_server_name(name)
                tc_id = getattr(msg, "tool_call_id", None)
                args = {}
                for tc in pending:
                    if tc.get("id") == tc_id:
                        args = tc.get("args") or {}
                        break
                content_str = _tool_content_to_str(msg.content)
                is_err = content_str.lower().startswith("error") or "exception" in content_str.lower()
                rlog.log_tool_call(
                    tool_name=bare,
                    server=server,
                    arguments=args,
                    tool_call_id=tc_id,
                    result_content=msg.content,
                    latency_ms=(time.perf_counter() - t0) * 1000 / max(len(new_msgs), 1),
                    validation_passed=not is_err,
                    validation_error=content_str[:200] if is_err else None,
                )
        return out

    return tools_node


def _tool_server_name(name: str) -> tuple[str, str]:
    bare = bare_tool_name(name)
    if bare == "fetch":
        return "fetch", "fetch"
    if name.startswith("fetch_"):
        return "fetch", bare
    if name.startswith("research_"):
        return "research", bare
    return "research", bare


def extract_facts_node(state: AgentState) -> dict:
    new_facts: list[dict] = []
    for msg in state.get("messages", []):
        if not isinstance(msg, ToolMessage):
            continue
        data = _parse_tool_json(msg.content)
        if not data:
            continue
        if isinstance(data, dict) and data.get("found") and data.get("paper"):
            p = data["paper"]
            new_facts.append(
                {
                    "paper_id": p.get("arxiv_id") or p.get("paperId", ""),
                    "title": p.get("title", ""),
                    "year": p.get("published", p.get("year")),
                    "source": "arxiv",
                    "snippet": (p.get("abstract") or "")[:300],
                }
            )
        elif isinstance(data, dict) and "papers" in data:
            src = "semantic_scholar" if data.get("sort_by") or data.get("query") else "arxiv"
            for p in data.get("papers", []):
                new_facts.append(
                    {
                        "paper_id": _best_paper_id(p),
                        "title": p.get("title", ""),
                        "year": p.get("published", p.get("year")),
                        "citation_count": p.get("citationCount"),
                        "source": src,
                        "snippet": (p.get("abstract") or "")[:300],
                    }
                )
        elif isinstance(data, dict) and data.get("paperId"):
            new_facts.append(
                {
                    "paper_id": _best_paper_id(data),
                    "title": data.get("title", ""),
                    "year": data.get("year"),
                    "citation_count": data.get("citationCount"),
                    "source": "semantic_scholar",
                    "snippet": (data.get("abstract") or "")[:300],
                }
            )
    _dbg("extract_facts", new=len(new_facts), total=len(state.get("facts", [])) + len(new_facts))
    return {"facts": new_facts}


def validate_node(state: AgentState) -> dict:
    """Collect ids from facts + tool results; auto-validate arXiv if LLM skipped the tool."""
    ids: set[str] = set()
    for f in state.get("facts", []):
        pid = f.get("paper_id", "")
        if pid:
            ids.add(str(pid))

    validated: list[str] = []
    for msg in state.get("messages", []):
        if not isinstance(msg, ToolMessage):
            continue
        if "validate_citation" not in (getattr(msg, "name", "") or ""):
            continue
        data = _parse_tool_json(msg.content)
        if not data:
            continue
        for r in data.get("results", []):
            if r.get("valid"):
                validated.append(str(r["id"]))

    new_facts: list[dict] = []

    # If LLM only validated but never fetched — seed ids from question (e.g. 1706.03762)
    if not ids:
        ids = set(_arxiv_ids_from_question(state.get("research_question", "")))

    missing = [i for i in ids if i not in validated]
    if missing:
        auto_val, auto_facts = _auto_validate_arxiv_ids(missing)
        validated.extend(auto_val)
        new_facts.extend(auto_facts)
        if auto_val:
            _dbg("validate auto-validated", ids=auto_val)

    validated = list(dict.fromkeys(validated))
    all_valid = bool(ids) and ids.issubset(set(validated))

    retry = state.get("validation_retry_count", 0)
    if ids and not all_valid:
        retry += 1

    cv = {
        "candidate_ids": list(ids),
        "validated_ids": validated,
        "all_valid": all_valid,
    }
    _dbg(
        "validate",
        candidates=cv["candidate_ids"],
        validated=validated,
        all_valid=all_valid,
        retry=retry,
        tool_calls=state.get("tool_calls_count", 0),
    )

    out: dict[str, Any] = {
        "validated_ids": validated,
        "citation_validation": cv,
        "validation_retry_count": retry,
        "phase": "validate",
    }
    if new_facts:
        out["facts"] = new_facts
    return out


def route_after_research(state: AgentState) -> str:
    messages = state.get("messages", [])
    if messages:
        last = messages[-1]
        if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
            _dbg("route research -> tools")
            decision, condition = "tools", "last_ai_message_has_tool_calls"
        else:
            _dbg("route research -> validate")
            decision, condition = "validate", "no_tool_calls_on_last_ai_message"
    else:
        decision, condition = "validate", "empty_messages"
    rlog = get_run_logger()
    if rlog:
        rlog.log_routing(
            "research", decision, condition=condition, state_snapshot=dict(state)
        )
    return decision


def route_after_validate(state: AgentState) -> str:
    cv = state.get("citation_validation", {})
    retries = state.get("validation_retry_count", 0)
    candidates = cv.get("candidate_ids", [])
    all_valid = cv.get("all_valid", False)

    if not REQUIRE_CITATION_VALIDATION or all_valid:
        _dbg("route validate -> prepare_answer", reason="ok")
        decision, condition = "prepare_answer", "citations_valid_or_validation_disabled"
    elif not candidates and state.get("validated_ids"):
        _dbg("route validate -> prepare_answer", reason="validated_only")
        decision, condition = "prepare_answer", "validated_ids_without_candidates"
    elif retries > MAX_VALIDATION_RETRIES:
        _dbg("route validate -> prepare_answer", reason="max_validation_retries")
        decision, condition = "prepare_answer", "max_validation_retries_exceeded"
    elif state.get("tool_calls_count", 0) >= MAX_TOOL_CALLS - 2:
        _dbg("route validate -> human_review", reason="tool_budget")
        decision, condition = "human_review", "tool_budget_near_cap"
    else:
        _dbg("route validate -> research", retries=retries)
        decision, condition = "research", "citation_validation_retry"

    rlog = get_run_logger()
    if rlog:
        rlog.log_routing(
            "validate", decision, condition=condition, state_snapshot=dict(state)
        )
        if decision == "human_review":
            rlog.log_guardrail(
                guardrail="hitl_interrupt",
                node="validate",
                detail=condition,
            )
    return decision


def make_prepare_answer_node(llm):
    def prepare_answer_node(state: AgentState) -> dict:
        payload = {
            "question": state["research_question"],
            "plan": state.get("plan", ""),
            "facts": state.get("facts", []),
            "validated_ids": state.get("validated_ids", []),
        }
        resp = invoke_llm_logged(
            llm,
            [
                SystemMessage(content=ANSWER_SYSTEM),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False, indent=2)),
            ],
            node="prepare_answer",
            call_kind="final_answer",
        )
        text = resp.content if hasattr(resp, "content") else str(resp)
        _dbg("prepare_answer done", chars=len(text))
        return {"final_answer": text, "phase": "done", "messages": [AIMessage(content=text)]}

    return prepare_answer_node


def human_review_node(state: AgentState) -> dict:
    rlog = get_run_logger()
    if rlog:
        cv = state.get("citation_validation", {})
        rlog.log_hitl_interrupt(
            reason="interrupt_before_human_review",
            state_snapshot=dict(state),
            next_nodes=["human_review"],
        )
    return {"awaiting_human": True, "phase": "validate"}
