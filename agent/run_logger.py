"""Structured JSONL run logging for Lab 5 agent (incremental flush to logs/)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from agent.config import (
    LAB5_ROOT,
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
    LLM_TOP_P,
    LOGS_DIR,
    MAX_GRAPH_STEPS,
    MAX_TOOL_CALLS,
    WALL_CLOCK_TIMEOUT_S,
)
from agent.llm import resolve_llm_endpoint

AGENT_VERSION = os.getenv("LAB5_AGENT_VERSION", "1.0.0")
LOG_TOOL_RESULT_MAX = int(os.getenv("LAB5_LOG_TOOL_RESULT_MAX", "4000"))
LOG_MESSAGE_MAX = int(os.getenv("LAB5_LOG_MESSAGE_MAX", "8000"))

_current: ContextVar["RunLogger | None"] = ContextVar("run_logger", default=None)
_run_counter_path = LOGS_DIR / ".run_counter"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_filename_part(s: str, max_len: int = 48) -> str:
    out = re.sub(r"[^\w\-.]+", "_", s.strip())
    return (out[:max_len] or "unknown").strip("_")


def _git_commit_hash() -> str | None:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=LAB5_ROOT,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if r.returncode == 0:
            return r.stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        pass
    return os.getenv("LAB5_GIT_COMMIT")


def _message_to_dict(msg: BaseMessage) -> dict[str, Any]:
    role = getattr(msg, "type", msg.__class__.__name__)
    d: dict[str, Any] = {"role": role, "content": _truncate(_tool_content_to_str(msg.content), LOG_MESSAGE_MAX)}
    if isinstance(msg, AIMessage):
        tc = getattr(msg, "tool_calls", None) or []
        if tc:
            d["tool_calls"] = [
                {"name": t.get("name"), "args": t.get("args"), "id": t.get("id")} for t in tc
            ]
    if isinstance(msg, ToolMessage):
        d["name"] = getattr(msg, "name", None)
        d["tool_call_id"] = getattr(msg, "tool_call_id", None)
    return d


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


def _truncate(s: str, max_len: int) -> str:
    if len(s) <= max_len:
        return s
    return s[: max_len - 20] + f"...[truncated {len(s)} chars]"


def _hash_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def _compact_state(state: dict[str, Any]) -> dict[str, Any]:
    return {
        "phase": state.get("phase"),
        "tool_calls_count": state.get("tool_calls_count", 0),
        "validation_retry_count": state.get("validation_retry_count", 0),
        "step_count": state.get("step_count", 0),
        "facts_count": len(state.get("facts") or []),
        "validated_ids_count": len(state.get("validated_ids") or []),
        "messages_count": len(state.get("messages") or []),
        "awaiting_human": state.get("awaiting_human"),
        "has_final_answer": bool(state.get("final_answer")),
    }


def _state_diff(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    b, a = _compact_state(before), _compact_state(after)
    diff: dict[str, Any] = {}
    for k in set(b) | set(a):
        if b.get(k) != a.get(k):
            diff[k] = {"before": b.get(k), "after": a.get(k)}
    return diff


def _normalize_tool_name(name: str) -> tuple[str, str]:
    """Return (server, bare_tool_name)."""
    for prefix in ("research_", "fetch_"):
        if name.startswith(prefix):
            return prefix.rstrip("_"), name[len(prefix) :]
    if name == "fetch":
        return "fetch", "fetch"
    return "research", name


def _estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Rough cost; local Ollama defaults to 0."""
    rate_in = float(os.getenv("LAB5_COST_PER_1M_INPUT", "0"))
    rate_out = float(os.getenv("LAB5_COST_PER_1M_OUTPUT", "0"))
    if rate_in == 0 and rate_out == 0:
        return 0.0
    return (input_tokens * rate_in + output_tokens * rate_out) / 1_000_000


def _load_expected_tools(task_id: str | None) -> list[str] | None:
    if not task_id:
        return None
    path = LAB5_ROOT / "eval" / "tasks.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        for task in data.get("tasks", []):
            if task.get("id") == task_id:
                et = task.get("expected_tools") or {}
                return list(et.get("must_include") or [])
    except (json.JSONDecodeError, OSError):
        pass
    return None


def _next_anonymous_run_id(model_slug: str) -> str:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    n = 1
    if _run_counter_path.exists():
        try:
            n = int(_run_counter_path.read_text(encoding="utf-8").strip()) + 1
        except ValueError:
            n = 1
    _run_counter_path.write_text(str(n), encoding="utf-8")
    while (LOGS_DIR / f"log_{model_slug}_{n:04d}.json").exists():
        n += 1
        _run_counter_path.write_text(str(n), encoding="utf-8")
    return f"{n:04d}"


def log_file_path(model_id: str, task_id: str | None) -> Path:
    model_slug = _sanitize_filename_part(model_id.replace("/", "_"))
    tid = _sanitize_filename_part(task_id) if task_id else _next_anonymous_run_id(model_slug)
    return LOGS_DIR / f"log_{model_slug}_{tid}.json"


class RunLogger:
    """Append-only JSONL logger; one event per line, flushed immediately."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = path.open("a", encoding="utf-8")
        self.run_id = str(uuid.uuid4())
        self.run_started = time.perf_counter()
        self._node_iteration = 0
        self._llm_calls = 0
        self._tool_call_records: list[dict[str, Any]] = []
        self._tool_retry_counts: dict[str, int] = {}
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._total_cost_usd = 0.0
        self._events: list[dict[str, Any]] = []
        self._tool_results_dir = path.parent / "tool_results" / self.run_id.replace("-", "")[:12]
        self._tool_results_dir.mkdir(parents=True, exist_ok=True)
        base, model_id, _ = resolve_llm_endpoint()
        self.model_id = model_id
        self.model_base_url = base

    def emit(self, event: dict[str, Any]) -> None:
        event.setdefault("ts", _now_iso())
        event.setdefault("run_id", self.run_id)
        self._events.append(event)
        self._fh.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        self._fh.flush()
        try:
            os.fsync(self._fh.fileno())
        except OSError:
            pass

    def close(self) -> None:
        try:
            self._fh.close()
        except OSError:
            pass

    def begin_run(
        self,
        *,
        task_id: str | None,
        thread_id: str,
        question: str,
        expected_tools: list[str] | None = None,
    ) -> None:
        expected_tools = expected_tools if expected_tools is not None else _load_expected_tools(task_id)
        self.emit(
            {
                "event_type": "run_start",
                "task_id": task_id,
                "thread_id": thread_id,
                "question": question,
                "model_id": self.model_id,
                "model_base_url": self.model_base_url,
                "agent_version": AGENT_VERSION,
                "git_commit": _git_commit_hash(),
                "log_path": str(self.path),
                "expected_tools": expected_tools,
                "budgets": {
                    "max_tool_calls": MAX_TOOL_CALLS,
                    "max_graph_steps": MAX_GRAPH_STEPS,
                    "wall_clock_timeout_s": WALL_CLOCK_TIMEOUT_S,
                    "max_output_tokens": LLM_MAX_TOKENS,
                },
                "sampling": {
                    "temperature": LLM_TEMPERATURE,
                    "top_p": LLM_TOP_P,
                },
            }
        )

    def log_node_enter(self, node: str, state: dict[str, Any]) -> int:
        self._node_iteration += 1
        it = self._node_iteration
        self.emit(
            {
                "event_type": "node_enter",
                "node": node,
                "iteration": it,
                "state_snapshot": _compact_state(state),
            }
        )
        return it

    def log_node_exit(
        self,
        node: str,
        iteration: int,
        *,
        state_before: dict[str, Any],
        state_update: dict[str, Any],
        duration_ms: float,
    ) -> None:
        merged = {**state_before, **state_update}
        self.emit(
            {
                "event_type": "node_exit",
                "node": node,
                "iteration": iteration,
                "duration_ms": round(duration_ms, 2),
                "state_update_keys": list(state_update.keys()),
                "state_diff": _state_diff(state_before, merged),
            }
        )

    def log_routing(
        self,
        from_node: str,
        decision: str,
        *,
        condition: str,
        state_snapshot: dict[str, Any] | None = None,
    ) -> None:
        self.emit(
            {
                "event_type": "routing",
                "from_node": from_node,
                "decision": decision,
                "condition": condition,
                "iteration": self._node_iteration,
                "state_snapshot": _compact_state(state_snapshot) if state_snapshot else None,
            }
        )

    def log_llm_call(
        self,
        *,
        node: str,
        call_kind: str,
        messages: list[BaseMessage],
        response: AIMessage | Any,
        latency_ms: float,
        error: str | None = None,
    ) -> None:
        self._llm_calls += 1
        meta = getattr(response, "response_metadata", None) or {}
        usage = meta.get("token_usage") or meta.get("usage") or {}
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            um = response.usage_metadata
            usage = {
                "input_tokens": getattr(um, "input_tokens", None) or usage.get("input_tokens"),
                "output_tokens": getattr(um, "output_tokens", None) or usage.get("output_tokens"),
                "total_tokens": getattr(um, "total_tokens", None) or usage.get("total_tokens"),
            }
        inp = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        out = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        total = int(usage.get("total_tokens") or inp + out)
        self._total_input_tokens += inp
        self._total_output_tokens += out
        cost = _estimate_cost_usd(self.model_id, inp, out)
        self._total_cost_usd += cost

        msg_payload = [_message_to_dict(m) for m in messages]
        raw_out = _tool_content_to_str(getattr(response, "content", response))
        prompts_hash = _hash_text(json.dumps(msg_payload, sort_keys=True, default=str))

        self.emit(
            {
                "event_type": "llm_call",
                "node": node,
                "call_kind": call_kind,
                "model_id": meta.get("model_name") or meta.get("model") or self.model_id,
                "messages": msg_payload,
                "messages_hash": prompts_hash,
                "raw_output": _truncate(raw_out, LOG_MESSAGE_MAX),
                "input_tokens": inp,
                "output_tokens": out,
                "total_tokens": total,
                "latency_ms": round(latency_ms, 2),
                "estimated_cost_usd": round(cost, 6),
                "cumulative_tokens": {
                    "input": self._total_input_tokens,
                    "output": self._total_output_tokens,
                },
                "cumulative_cost_usd": round(self._total_cost_usd, 6),
                "temperature": LLM_TEMPERATURE,
                "top_p": LLM_TOP_P,
                "max_tokens": LLM_MAX_TOKENS,
                "stop_reason": meta.get("finish_reason") or meta.get("stop_reason"),
                "error": error,
            }
        )

    def log_llm_error(self, *, node: str, call_kind: str, exc: BaseException, latency_ms: float) -> None:
        self.emit(
            {
                "event_type": "error",
                "scope": "llm_call",
                "node": node,
                "call_kind": call_kind,
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "latency_ms": round(latency_ms, 2),
                "recovered": False,
            }
        )

    def log_tool_call(
        self,
        *,
        tool_name: str,
        server: str,
        arguments: dict[str, Any],
        tool_call_id: str | None,
        result_content: Any,
        latency_ms: float,
        validation_passed: bool = True,
        validation_error: str | None = None,
        exc: BaseException | None = None,
    ) -> None:
        args_key = json.dumps({"name": tool_name, "args": arguments}, sort_keys=True, default=str)
        attempt = self._tool_retry_counts.get(args_key, 0) + 1
        self._tool_retry_counts[args_key] = attempt

        raw = _tool_content_to_str(result_content) if result_content is not None else ""
        parsed: dict[str, Any] | None = None
        cache_hit: bool | None = None
        http_status: int | None = None
        error_type: str | None = None
        retriable: bool | None = None

        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    cache_hit = parsed.get("from_cache")
                    if parsed.get("error"):
                        error_type = str(parsed.get("error"))
                        msg = str(parsed.get("message", "")).lower()
                        retriable = any(
                            x in msg or x in error_type.lower()
                            for x in ("timeout", "429", "503", "502", "rate")
                        )
                    if parsed.get("status") == 404:
                        retriable = False
            except json.JSONDecodeError:
                parsed = None

        full_path: str | None = None
        if len(raw) > LOG_TOOL_RESULT_MAX:
            seq = len(self._tool_call_records)
            full_path = str(self._tool_results_dir / f"{seq:04d}_{tool_name}.json")
            Path(full_path).write_text(raw, encoding="utf-8")

        record = {
            "tool_name": tool_name,
            "server": server,
            "arguments": arguments,
            "tool_call_id": tool_call_id,
            "attempt": attempt,
            "latency_ms": round(latency_ms, 2),
            "validation_passed": validation_passed,
            "validation_error": validation_error,
            "cache_hit": cache_hit,
            "http_status": http_status,
            "error_type": error_type,
            "retriable": retriable,
            "exception_type": type(exc).__name__ if exc else None,
            "exception_message": str(exc) if exc else None,
            "result_preview": _truncate(raw, 500),
        }
        self._tool_call_records.append(record)

        self.emit(
            {
                "event_type": "tool_call",
                **record,
                "result_preview": _truncate(raw, LOG_TOOL_RESULT_MAX),
                "full_result_path": full_path,
            }
        )

    def log_budget(
        self,
        *,
        node: str,
        tool_calls_count: int,
        graph_step: int | None = None,
        budget_hit: str | None = None,
        exit_node: str | None = None,
    ) -> None:
        elapsed_s = time.perf_counter() - self.run_started
        self.emit(
            {
                "event_type": "budget",
                "node": node,
                "cumulative_tool_calls": tool_calls_count,
                "cap_tool_calls": MAX_TOOL_CALLS,
                "cumulative_tokens": {
                    "input": self._total_input_tokens,
                    "output": self._total_output_tokens,
                },
                "cap_max_output_tokens_per_call": LLM_MAX_TOKENS,
                "wall_clock_elapsed_s": round(elapsed_s, 2),
                "wall_clock_cap_s": WALL_CLOCK_TIMEOUT_S,
                "graph_step": graph_step,
                "budget_hit": budget_hit,
                "exit_node": exit_node,
            }
        )

    def log_guardrail(
        self,
        *,
        guardrail: str,
        node: str,
        detail: str,
    ) -> None:
        self.emit(
            {
                "event_type": "guardrail",
                "guardrail": guardrail,
                "node": node,
                "detail": detail,
            }
        )

    def log_hitl_interrupt(
        self,
        *,
        reason: str,
        state_snapshot: dict[str, Any],
        next_nodes: list[str] | None = None,
    ) -> None:
        self.emit(
            {
                "event_type": "hitl_interrupt",
                "reason": reason,
                "next_nodes": next_nodes,
                "state_snapshot": _compact_state(state_snapshot),
                "reviewer_payload": {
                    "research_question": state_snapshot.get("research_question"),
                    "validated_ids": state_snapshot.get("validated_ids"),
                    "citation_validation": state_snapshot.get("citation_validation"),
                    "facts_count": len(state_snapshot.get("facts") or []),
                    "tool_calls_count": state_snapshot.get("tool_calls_count"),
                },
            }
        )

    def log_hitl_resume(self, *, thread_id: str) -> None:
        self.emit(
            {
                "event_type": "hitl_resume",
                "thread_id": thread_id,
            }
        )

    def log_error_recovery(
        self,
        *,
        scope: str,
        exc: BaseException,
        retry_policy: str | None,
        backoff_s: float | None,
        attempt: int,
        recovered: bool,
    ) -> None:
        self.emit(
            {
                "event_type": "error",
                "scope": scope,
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "retry_policy": retry_policy,
                "backoff_s": backoff_s,
                "attempt": attempt,
                "recovered": recovered,
            }
        )

    def _derive_metrics(
        self,
        result: dict[str, Any],
        *,
        expected_tools: list[str] | None,
        interrupted: bool,
    ) -> dict[str, Any]:
        called_tools = [r["tool_name"] for r in self._tool_call_records]
        expected = expected_tools or []
        expected_set = set(expected)
        called_set = set(called_tools)

        repeated = 0
        seen: dict[str, int] = {}
        for r in self._tool_call_records:
            key = json.dumps({"name": r["tool_name"], "args": r["arguments"]}, sort_keys=True, default=str)
            seen[key] = seen.get(key, 0) + 1
        repeated = sum(1 for c in seen.values() if c > 1)

        final = result.get("final_answer") or ""
        grounded_ids: set[str] = set()
        for r in self._tool_call_records:
            raw = r.get("result_preview") or ""
            grounded_ids.update(re.findall(r"\b\d{4}\.\d{4,5}(?:v\d+)?\b", raw))
        for f in result.get("facts") or []:
            pid = str(f.get("paper_id", ""))
            if re.match(r"^\d{4}\.\d{4,5}", pid):
                grounded_ids.add(pid)
        cited_in_answer = set(re.findall(r"\b\d{4}\.\d{4,5}(?:v\d+)?\b", final))
        ungrounded = cited_in_answer - grounded_ids

        tool_selection_accuracy: float | None = None
        if expected_set:
            tool_selection_accuracy = len(expected_set & called_set) / len(expected_set)

        return {
            "tool_selection_accuracy": tool_selection_accuracy,
            "expected_tools": expected,
            "called_tools": called_tools,
            "called_tools_unique": list(dict.fromkeys(called_tools)),
            "missing_expected_tools": sorted(expected_set - called_set),
            "extra_tools": sorted(called_set - expected_set),
            "repeated_identical_tool_calls": repeated,
            "unnecessary_tool_calls_estimate": max(0, len(called_tools) - len(set(called_tools))),
            "ungrounded_arxiv_ids_in_answer": sorted(ungrounded),
            "ungrounded_claims_count": len(ungrounded),
            "failed_tool_validations": sum(
                1 for r in self._tool_call_records if not r.get("validation_passed", True)
            ),
            "total_llm_calls": self._llm_calls,
            "total_tool_calls": len(self._tool_call_records),
            "interrupted": interrupted,
        }

    def finalize(
        self,
        result: dict[str, Any],
        *,
        task_id: str | None,
        thread_id: str,
        interrupted: bool = False,
        terminal_state: str | None = None,
    ) -> None:
        elapsed_s = time.perf_counter() - self.run_started
        expected_tools = _load_expected_tools(task_id)
        if interrupted:
            terminal = terminal_state or "hitl_interrupt"
        elif result.get("error"):
            terminal = "error"
        elif result.get("final_answer"):
            terminal = terminal_state or "success"
        else:
            terminal = terminal_state or "incomplete"

        derived = self._derive_metrics(
            result, expected_tools=expected_tools, interrupted=interrupted
        )

        self.emit(
            {
                "event_type": "budget",
                "node": "run_end",
                "cumulative_tool_calls": result.get("tool_calls_count", 0),
                "cap_tool_calls": MAX_TOOL_CALLS,
                "wall_clock_elapsed_s": round(elapsed_s, 2),
                "wall_clock_cap_s": WALL_CLOCK_TIMEOUT_S,
                "budget_hit": result.get("budget_hit"),
            }
        )
        self.emit(
            {
                "event_type": "run_end",
                "task_id": task_id,
                "thread_id": thread_id,
                "terminal_state": terminal,
                "phase": result.get("phase"),
                "final_answer": result.get("final_answer"),
                "validated_ids": result.get("validated_ids", []),
                "plan": result.get("plan"),
                "tool_calls_count": result.get("tool_calls_count", 0),
                "total_node_iterations": self._node_iteration,
                "total_llm_calls": self._llm_calls,
                "total_tool_calls": len(self._tool_call_records),
                "total_input_tokens": self._total_input_tokens,
                "total_output_tokens": self._total_output_tokens,
                "total_tokens": self._total_input_tokens + self._total_output_tokens,
                "total_cost_usd": round(self._total_cost_usd, 6),
                "wall_clock_s": round(elapsed_s, 2),
                "tool_calls_sequence": [
                    {"tool": r["tool_name"], "server": r["server"], "attempt": r["attempt"]}
                    for r in self._tool_call_records
                ],
                "derived_metrics": derived,
                "interrupted": interrupted,
            }
        )
        self.close()


def get_run_logger() -> RunLogger | None:
    if os.getenv("LAB5_DISABLE_LOG", "").lower() in ("1", "true", "yes"):
        return None
    return _current.get()


def set_run_logger(logger: RunLogger | None) -> None:
    _current.set(logger)


def reopen_run_logger(
    *,
    task_id: str | None = None,
    thread_id: str = "cli-run-1",
) -> RunLogger | None:
    """Append to an existing log file (e.g. after HITL --resume)."""
    if os.getenv("LAB5_DISABLE_LOG", "").lower() in ("1", "true", "yes"):
        return None
    _, model_id, _ = resolve_llm_endpoint()
    path = log_file_path(model_id, task_id)
    if not path.exists():
        return start_run_logger(task_id=task_id, thread_id=thread_id, question="")
    logger = RunLogger(path)
    logger.emit(
        {
            "event_type": "run_resume",
            "task_id": task_id,
            "thread_id": thread_id,
        }
    )
    set_run_logger(logger)
    return logger


def start_run_logger(
    *,
    task_id: str | None = None,
    thread_id: str = "cli-run-1",
    question: str = "",
) -> RunLogger | None:
    if os.getenv("LAB5_DISABLE_LOG", "").lower() in ("1", "true", "yes"):
        return None
    _, model_id, _ = resolve_llm_endpoint()
    path = log_file_path(model_id, task_id)
    logger = RunLogger(path)
    logger.begin_run(task_id=task_id, thread_id=thread_id, question=question)
    set_run_logger(logger)
    return logger


def stop_run_logger(
    result: dict[str, Any],
    *,
    task_id: str | None = None,
    thread_id: str = "cli-run-1",
    interrupted: bool = False,
    terminal_state: str | None = None,
) -> Path | None:
    logger = get_run_logger()
    if logger is None:
        return None
    try:
        logger.finalize(
            result,
            task_id=task_id,
            thread_id=thread_id,
            interrupted=interrupted,
            terminal_state=terminal_state,
        )
        return logger.path
    finally:
        set_run_logger(None)


def invoke_llm_logged(llm: Any, messages: list[BaseMessage], *, node: str, call_kind: str) -> Any:
    """Invoke LLM and emit llm_call log event."""
    logger = get_run_logger()
    t0 = time.perf_counter()
    try:
        resp = llm.invoke(messages)
    except Exception as exc:
        if logger:
            logger.log_llm_error(
                node=node, call_kind=call_kind, exc=exc, latency_ms=(time.perf_counter() - t0) * 1000
            )
        raise
    if logger:
        logger.log_llm_call(
            node=node,
            call_kind=call_kind,
            messages=messages,
            response=resp,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )
    return resp


def _wrap_node_finish(
    logger: RunLogger | None,
    node_name: str,
    iteration: int,
    state_before: dict[str, Any],
    update: dict[str, Any],
    t0: float,
) -> dict[str, Any]:
    if logger:
        logger.log_node_exit(
            node_name,
            iteration,
            state_before=state_before,
            state_update=update,
            duration_ms=(time.perf_counter() - t0) * 1000,
        )
        tc = update.get("tool_calls_count", state_before.get("tool_calls_count", 0))
        logger.log_budget(node=node_name, tool_calls_count=tc)
        if node_name == "research" and tc >= MAX_TOOL_CALLS:
            logger.log_guardrail(
                guardrail="tool_call_budget",
                node=node_name,
                detail=f"tool_calls_count={tc} >= cap {MAX_TOOL_CALLS}",
            )
    return update


def wrap_node(node_name: str, fn: Any) -> Any:
    """Wrap a LangGraph node for logging. Supports both sync and async node functions."""

    import asyncio

    if asyncio.iscoroutinefunction(fn):

        async def async_wrapped(state: dict[str, Any], *args: Any, **kwargs: Any) -> dict:
            logger = get_run_logger()
            state_dict = dict(state)
            t0 = time.perf_counter()
            it = logger.log_node_enter(node_name, state_dict) if logger else 0
            try:
                update = await fn(state, *args, **kwargs)
            except Exception as exc:
                if logger:
                    logger.log_error_recovery(
                        scope=f"node:{node_name}",
                        exc=exc,
                        retry_policy=None,
                        backoff_s=None,
                        attempt=1,
                        recovered=False,
                    )
                raise
            return _wrap_node_finish(logger, node_name, it, state_dict, update, t0)

        return async_wrapped

    def sync_wrapped(state: dict[str, Any], *args: Any, **kwargs: Any) -> dict:
        logger = get_run_logger()
        state_dict = dict(state)
        t0 = time.perf_counter()
        it = logger.log_node_enter(node_name, state_dict) if logger else 0
        try:
            update = fn(state, *args, **kwargs)
        except Exception as exc:
            if logger:
                logger.log_error_recovery(
                    scope=f"node:{node_name}",
                    exc=exc,
                    retry_policy=None,
                    backoff_s=None,
                    attempt=1,
                    recovered=False,
                )
            raise
        return _wrap_node_finish(logger, node_name, it, state_dict, update, t0)

    return sync_wrapped
