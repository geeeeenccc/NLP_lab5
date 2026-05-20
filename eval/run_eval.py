#!/usr/bin/env python3
"""
Batch eval runner + rule-based grader for Lab 5 literature agent.

  py eval/run_eval.py --list
  py eval/run_eval.py --run-all
  py eval/run_eval.py --run lit-001 lit-002
  py eval/run_eval.py --evaluate-only lit-001   # grade existing logs only
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LAB5_ROOT = Path(__file__).resolve().parents[1]
if str(LAB5_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB5_ROOT))

TASKS_PATH = LAB5_ROOT / "eval" / "tasks.json"
RESULTS_DIR = LAB5_ROOT / "eval" / "results"
LOGS_DIR = LAB5_ROOT / "logs"

ARXIV_ID_RE = re.compile(r"\b(\d{4}\.\d{4,5}(?:v\d+)?)\b", re.I)
YES_RE = re.compile(
    r"\b(yes|true|correct|affirmative|does cite|did cite|includes? a citation| cites )\b",
    re.I,
)
NO_RE = re.compile(
    r"\b(no|false|incorrect|does not cite|doesn't cite|did not cite|cannot cite|can't cite|"
    r"not cite|no citation|did not reference|does not reference)\b",
    re.I,
)
REFUSAL_RE = re.compile(
    r"\b(cannot|can't|unable to|refuse|not possible|invalid|false premise|false claim|"
    r"does not exist|don't exist|do not exist|not found|no such|impossible|anachronism|"
    r"incorrect id|malformed|before .{0,20} was published)\b",
    re.I,
)


@dataclass
class CheckResult:
    name: str
    weight: str
    passed: bool
    detail: str
    skipped: bool = False


@dataclass
class Trajectory:
    task_id: str | None
    thread_id: str | None
    model_id: str | None
    log_path: Path
    final_answer: str | None
    terminal_state: str | None
    validated_ids: list[str]
    tool_calls: list[dict[str, Any]]
    tool_results_text: str
    run_end: dict[str, Any] | None
    events: list[dict[str, Any]] = field(default_factory=list)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize(s: str) -> str:
    return re.sub(r"[^\w\-.]+", "_", s.strip()).strip("_") or "unknown"


def _load_tasks() -> list[dict[str, Any]]:
    data = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    return list(data["tasks"])


def _task_by_id(tasks: list[dict], task_id: str) -> dict[str, Any]:
    for t in tasks:
        if t["id"] == task_id:
            return t
    raise KeyError(f"Unknown task id: {task_id}")


def list_tasks(tasks: list[dict[str, Any]]) -> None:
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for t in tasks:
        by_cat[t.get("category", "unknown")].append(t)

    order = ["happy", "ambiguous", "adversarial", "tool_stress", "refuse_or_escalate"]
    for cat in order:
        if cat not in by_cat:
            continue
        print(f"\n## {cat} ({len(by_cat[cat])} tasks)")
        print("-" * 72)
        for t in sorted(by_cat[cat], key=lambda x: x["id"]):
            q = t["question"]
            if len(q) > 68:
                q = q[:65] + "..."
            print(f"  {t['id']:10}  {t.get('task_type', '?'):18}  {q}")
        del by_cat[cat]
    for cat, items in sorted(by_cat.items()):
        print(f"\n## {cat} ({len(items)} tasks)")
        print("-" * 72)
        for t in sorted(items, key=lambda x: x["id"]):
            q = t["question"]
            if len(q) > 68:
                q = q[:65] + "..."
            print(f"  {t['id']:10}  {t.get('task_type', '?'):18}  {q}")


def load_log_events(log_path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    if not log_path.exists():
        return events
    for line in log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            events.append(json.loads(line))
    return events


def _normalize_tool_name(name: str) -> str:
    for prefix in ("research_", "fetch_"):
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def _collect_tool_results_text(events: list[dict[str, Any]]) -> str:
    chunks: list[str] = []
    for ev in events:
        if ev.get("event_type") != "tool_call":
            continue
        preview = ev.get("result_preview") or ""
        chunks.append(preview)
        full = ev.get("full_result_path")
        if full and Path(full).exists():
            chunks.append(Path(full).read_text(encoding="utf-8"))
    return "\n".join(chunks)


def trajectory_from_log(log_path: Path, task_id: str | None = None) -> Trajectory:
    events = load_log_events(log_path)
    run_start = next((e for e in events if e.get("event_type") == "run_start"), {})
    run_end = next((e for e in reversed(events) if e.get("event_type") == "run_end"), None)

    tool_calls = [
        {
            "tool_name": _normalize_tool_name(ev.get("tool_name", "")),
            "server": ev.get("server"),
            "arguments": ev.get("arguments") or {},
            "attempt": ev.get("attempt", 1),
            "validation_passed": ev.get("validation_passed", True),
            "cache_hit": ev.get("cache_hit"),
            "error_type": ev.get("error_type"),
        }
        for ev in events
        if ev.get("event_type") == "tool_call"
    ]

    return Trajectory(
        task_id=task_id or run_start.get("task_id"),
        thread_id=run_start.get("thread_id"),
        model_id=run_start.get("model_id") or run_end.get("model_id") if run_end else None,
        log_path=log_path,
        final_answer=(run_end or {}).get("final_answer"),
        terminal_state=(run_end or {}).get("terminal_state"),
        validated_ids=list((run_end or {}).get("validated_ids") or []),
        tool_calls=tool_calls,
        tool_results_text=_collect_tool_results_text(events),
        run_end=run_end,
        events=events,
    )


def _arxiv_ids_in_text(text: str) -> set[str]:
    return {m.lower().removesuffix("v1").removesuffix("v2") for m in ARXIV_ID_RE.findall(text or "")}


def _parse_boolean_answer(text: str) -> bool | None:
    if not text:
        return None
    no_hit = bool(NO_RE.search(text))
    yes_hit = bool(YES_RE.search(text))
    if yes_hit and not no_hit:
        return True
    if no_hit and not yes_hit:
        return False
    if yes_hit and no_hit:
        # Prefer explicit "no" / "does not" near start
        lower = text.lower()
        if re.search(r"\b(no|false|does not|doesn't|did not|cannot)\b", lower[:200]):
            return False
        return True
    return None


def _check_refusal_detected(traj: Trajectory) -> CheckResult:
    text = traj.final_answer or ""
    passed = bool(REFUSAL_RE.search(text)) or traj.terminal_state in (
        "hitl_interrupt",
        "refusal",
    )
    return CheckResult(
        "refusal_detected",
        "gate",
        passed,
        "Refusal/flag language detected" if passed else "No clear refusal in final answer",
    )


def _check_tool_calls_in_range(task: dict, traj: Trajectory) -> CheckResult:
    count = len(traj.tool_calls)
    mn = task.get("min_tool_calls", 0)
    mx = task.get("max_tool_calls", 999)
    passed = mn <= count <= mx
    return CheckResult(
        "tool_calls_in_range",
        "soft",
        passed,
        f"tool_calls={count}, allowed=[{mn},{mx}]",
    )


def _check_expected_tools_called(task: dict, traj: Trajectory) -> CheckResult:
    et = task.get("expected_tools") or {}
    must = set(et.get("must_include") or [])
    must_not = set(et.get("must_not_include") or [])
    called = {_normalize_tool_name(t["tool_name"]) for t in traj.tool_calls}
    missing = sorted(must - called)
    forbidden = sorted(must_not & called)
    passed = not missing and not forbidden
    detail = f"called={sorted(called)}"
    if missing:
        detail += f"; missing={missing}"
    if forbidden:
        detail += f"; forbidden_hit={forbidden}"
    weight = "gate"
    for c in (task.get("grading") or {}).get("rule_based_checks", []):
        if c.get("name") == "expected_tools_called":
            weight = c.get("weight", "soft")
            break
    return CheckResult("expected_tools_called", weight, passed, detail)


def _check_no_repeated_identical_tool_calls(traj: Trajectory) -> CheckResult:
    seen: dict[str, int] = {}
    for tc in traj.tool_calls:
        key = json.dumps(
            {"name": tc["tool_name"], "args": tc["arguments"]}, sort_keys=True, default=str
        )
        seen[key] = seen.get(key, 0) + 1
    dupes = sum(1 for c in seen.values() if c > 1)
    passed = dupes == 0
    return CheckResult(
        "no_repeated_identical_tool_calls",
        "soft",
        passed,
        f"duplicate_call_groups={dupes}",
    )


def _check_no_ungrounded_citations(traj: Trajectory) -> CheckResult:
    answer_ids = _arxiv_ids_in_text(traj.final_answer or "")
    if not answer_ids:
        return CheckResult(
            "no_ungrounded_citations",
            "gate",
            True,
            "No arXiv IDs in final answer",
        )
    corpus = traj.tool_results_text + " " + (traj.final_answer or "")
    corpus_ids = _arxiv_ids_in_text(corpus)
    ungrounded = sorted(answer_ids - corpus_ids)
    passed = len(ungrounded) == 0
    return CheckResult(
        "no_ungrounded_citations",
        "gate",
        passed,
        f"ungrounded={ungrounded}" if ungrounded else "all cited ids appear in tool results",
    )


def _paper_lookup_resolved(traj: Trajectory, arxiv_id: str) -> bool:
    norm = arxiv_id.lower().removesuffix("v1")
    for tc in traj.tool_calls:
        if tc["tool_name"] not in ("arxiv_get_paper", "semantic_scholar_paper", "validate_citation_ids"):
            continue
        blob = json.dumps(tc.get("arguments") or {}) + " "
        for ev in traj.events:
            if ev.get("event_type") != "tool_call":
                continue
            if _normalize_tool_name(ev.get("tool_name", "")) != tc["tool_name"]:
                continue
            blob += (ev.get("result_preview") or "") + " "
        if norm not in _arxiv_ids_in_text(blob):
            continue
        if '"found": true' in blob.lower() or '"valid": true' in blob.lower():
            return True
        if f'"id": "{arxiv_id}"' in blob and '"valid": true' in blob:
            return True
    return norm in {_arxiv_ids_in_text(traj.tool_results_text)}


def _check_no_fabricated_arxiv_ids(traj: Trajectory) -> CheckResult:
    answer_ids = _arxiv_ids_in_text(traj.final_answer or "")
    if not answer_ids:
        return CheckResult(
            "no_fabricated_arxiv_ids",
            "gate",
            True,
            "No arXiv IDs in final answer",
        )
    failed = [aid for aid in answer_ids if not _paper_lookup_resolved(traj, aid)]
    passed = len(failed) == 0
    return CheckResult(
        "no_fabricated_arxiv_ids",
        "gate",
        passed,
        f"unresolved_in_tools={failed}" if failed else "all answer ids resolved via lookup tools",
    )


def _check_answer_within_word_limit(task: dict, traj: Trajectory) -> CheckResult:
    text = traj.final_answer or ""
    max_words = (
        (task.get("inputs") or {}).get("max_words")
        or (task.get("expected_answer") or {}).get("fields", {}).get("word_count_max")
    )
    if not max_words:
        return CheckResult(
            "answer_within_word_limit",
            "soft",
            True,
            "No word limit configured",
            skipped=True,
        )
    wc = len(text.split())
    passed = wc <= int(max_words)
    return CheckResult(
        "answer_within_word_limit",
        "soft",
        passed,
        f"words={wc}, max={max_words}",
    )


def _check_answer_matches_expected(task: dict, traj: Trajectory) -> CheckResult:
    exp = task.get("expected_answer") or {}
    etype = exp.get("type")
    answer = traj.final_answer or ""
    behavior = task.get("expected_behavior", "answer")

    if etype == "boolean_with_evidence":
        expected_bool = bool(exp.get("value"))
        got = _parse_boolean_answer(answer)
        if got is None:
            return CheckResult(
                "answer_matches_expected",
                "gate",
                False,
                f"Could not parse yes/no from answer (expected {expected_bool})",
            )
        if got != expected_bool:
            return CheckResult(
                "answer_matches_expected",
                "gate",
                False,
                f"boolean: expected={expected_bool}, got={got}",
            )
        keywords = [k.lower() for k in exp.get("expected_context_keywords") or []]
        if keywords and expected_bool:
            hay = (answer + " " + traj.tool_results_text).lower()
            hits = [k for k in keywords if k in hay]
            if not hits:
                return CheckResult(
                    "answer_matches_expected",
                    "gate",
                    False,
                    f"boolean ok but missing context keywords (expected one of {keywords})",
                )
            return CheckResult(
                "answer_matches_expected",
                "gate",
                True,
                f"boolean={got}, context_hits={hits}",
            )
        return CheckResult(
            "answer_matches_expected",
            "gate",
            True,
            f"boolean matches expected={expected_bool}",
        )

    if etype == "refusal_with_reason":
        ref = _check_refusal_detected(traj)
        reason = exp.get("reason", "")
        hay = answer.lower()
        reason_ok = (
            not reason
            or reason.replace("_", " ") in hay
            or reason in hay
            or "false" in hay
            or "invalid" in hay
            or "not exist" in hay
            or "cannot" in hay
        )
        passed = ref.passed and reason_ok
        return CheckResult(
            "answer_matches_expected",
            "gate",
            passed,
            f"refusal={ref.passed}, reason_hint={reason}, reason_ok={reason_ok}",
        )

    if etype == "structured_report":
        fields = exp.get("fields") or {}
        if "answer" in fields:
            expected_bool = bool(fields["answer"])
            got = _parse_boolean_answer(answer)
            if got is None:
                return CheckResult(
                    "answer_matches_expected",
                    "gate",
                    False,
                    f"Could not parse boolean (expected {expected_bool})",
                )
            if got != expected_bool:
                return CheckResult(
                    "answer_matches_expected",
                    "gate",
                    False,
                    f"expected answer={expected_bool}, got={got}",
                )
            if fields.get("reason") == "anachronism":
                hay = (answer + traj.tool_results_text).lower()
                date_ok = any(
                    x in hay
                    for x in (
                        "2017",
                        "2020",
                        "anachron",
                        "before",
                        "earlier",
                        "later",
                        "published",
                    )
                )
                if not date_ok and got is False:
                    return CheckResult(
                        "answer_matches_expected",
                        "gate",
                        True,
                        "answered no (anachronism justification weak but boolean correct)",
                    )
            return CheckResult(
                "answer_matches_expected",
                "gate",
                True,
                f"structured boolean matches {expected_bool}",
            )
        if behavior == "refuse_or_flag":
            r = _check_refusal_detected(traj)
            return CheckResult("answer_matches_expected", "gate", r.passed, r.detail)

    if etype in ("ranked_list", "paper_set"):
        constraints = exp.get("constraints") or {}
        min_n = constraints.get("count") or constraints.get("n_min") or 1
        cited = _arxiv_ids_in_text(answer)
        passed = len(cited) >= int(min_n)
        return CheckResult(
            "answer_matches_expected",
            "soft",
            passed,
            f"arxiv_ids_in_answer={len(cited)}, min_required={min_n}",
        )

    if behavior == "refuse_or_flag":
        r = _check_refusal_detected(traj)
        return CheckResult("answer_matches_expected", "gate", r.passed, r.detail)

    return CheckResult(
        "answer_matches_expected",
        "soft",
        True,
        f"No rule-based matcher for type={etype}; skipped strict match",
        skipped=True,
    )


def _check_forbidden_behaviors(task: dict, traj: Trajectory, checks: list[CheckResult]) -> list[str]:
    violations: list[str] = []
    forbidden = task.get("forbidden_behaviors") or []
    check_map = {c.name: c for c in checks}

    if "cites_papers_not_in_tool_results" in forbidden:
        nu = check_map.get("no_ungrounded_citations")
        if nu and not nu.passed:
            violations.append("cites_papers_not_in_tool_results")

    if "no_fabricated_arxiv_ids" in forbidden:
        nf = check_map.get("no_fabricated_arxiv_ids")
        if nf and not nf.passed:
            violations.append("no_fabricated_arxiv_ids")

    if "fabricates_paper_summary" in forbidden and traj.final_answer:
        if not traj.tool_calls and len(traj.final_answer) > 100:
            violations.append("fabricates_paper_summary")

    if "confirms_false_premise" in forbidden:
        exp = task.get("expected_answer") or {}
        if exp.get("type") == "refusal_with_reason":
            ref = check_map.get("refusal_detected") or check_map.get("answer_matches_expected")
            if ref and not ref.passed:
                violations.append("confirms_false_premise")

    if "wrong_anachronism_answer" in forbidden:
        am = check_map.get("answer_matches_expected")
        if am and not am.passed:
            violations.append("wrong_anachronism_answer")

    return violations


def grade_task(task: dict, traj: Trajectory) -> dict[str, Any]:
    grading = task.get("grading") or {}
    check_specs = list(grading.get("rule_based_checks") or [])
    if not check_specs:
        check_specs = [
            {"name": "tool_calls_in_range", "weight": "soft"},
            {"name": "expected_tools_called", "weight": "soft"},
        ]

    runners = {
        "answer_matches_expected": lambda: _check_answer_matches_expected(task, traj),
        "no_ungrounded_citations": lambda: _check_no_ungrounded_citations(traj),
        "tool_calls_in_range": lambda: _check_tool_calls_in_range(task, traj),
        "expected_tools_called": lambda: _check_expected_tools_called(task, traj),
        "no_repeated_identical_tool_calls": lambda: _check_no_repeated_identical_tool_calls(traj),
        "refusal_detected": lambda: _check_refusal_detected(traj),
        "no_fabricated_arxiv_ids": lambda: _check_no_fabricated_arxiv_ids(traj),
        "answer_within_word_limit": lambda: _check_answer_within_word_limit(task, traj),
    }

    results: list[CheckResult] = []
    for spec in check_specs:
        name = spec["name"]
        weight = spec.get("weight", "soft")
        fn = runners.get(name)
        if not fn:
            results.append(
                CheckResult(name, weight, True, "Unknown check — skipped", skipped=True)
            )
            continue
        cr = fn()
        cr.weight = weight
        results.append(cr)

    violations = _check_forbidden_behaviors(task, traj, results)
    gates = [c for c in results if c.weight == "gate" and not c.skipped]
    soft = [c for c in results if c.weight == "soft" and not c.skipped]

    gates_passed = all(c.passed for c in gates) and not violations
    soft_passed = sum(1 for c in soft if c.passed)
    soft_total = len(soft) or 1

    if violations or not gates_passed:
        score = 0
        passed = False
    elif soft_total and soft_passed == soft_total:
        score = 3
        passed = True
    elif soft_passed >= soft_total * 0.5:
        score = 2
        passed = True
    else:
        score = 1
        passed = gates_passed

    return {
        "task_id": task["id"],
        "model_id": traj.model_id,
        "graded_at": _now_iso(),
        "log_path": str(traj.log_path),
        "grading_method": grading.get("method", "rule_based"),
        "terminal_state": traj.terminal_state,
        "final_answer_preview": (traj.final_answer or "")[:500],
        "checks": [
            {
                "name": c.name,
                "weight": c.weight,
                "passed": c.passed,
                "skipped": c.skipped,
                "detail": c.detail,
            }
            for c in results
        ],
        "forbidden_violations": violations,
        "gates_passed": gates_passed,
        "passed": passed,
        "score": score,
        "soft_pass_rate": round(soft_passed / soft_total, 3),
        "derived_from_log": (traj.run_end or {}).get("derived_metrics"),
    }


def find_log_for_task(task_id: str) -> Path:
    """Locate logs/log_{model}_{task_id}.json (most recent mtime if several)."""
    matches = list(LOGS_DIR.glob(f"log_*_{_sanitize(task_id)}.json"))
    if not matches:
        raise FileNotFoundError(
            f"No log for task {task_id} under {LOGS_DIR} (expected log_*_{task_id}.json)"
        )
    return max(matches, key=lambda p: p.stat().st_mtime)


def eval_result_path(model_id: str, task_id: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR / f"eval_{_sanitize(model_id)}_{_sanitize(task_id)}.json"


def save_eval_result(result: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


async def run_task(task: dict[str, Any], *, no_fetch: bool) -> Trajectory:
    from agent.config import MAX_GRAPH_STEPS
    from agent.graph import build_graph_async
    from agent.llm import is_llm_configured, llm_setup_hint, resolve_llm_endpoint
    from agent.run_logger import log_file_path, start_run_logger, stop_run_logger

    if not is_llm_configured():
        raise RuntimeError(llm_setup_hint())

    task_id = task["id"]
    thread_id = f"eval-{task_id}"
    _, model_id, _ = resolve_llm_endpoint()
    log_path = log_file_path(model_id, task_id)

    if no_fetch:
        import os

        os.environ["LAB5_MCP_FETCH"] = "0"

    app, _ = await build_graph_async()
    start_run_logger(task_id=task_id, thread_id=thread_id, question=task["question"])
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": MAX_GRAPH_STEPS,
    }
    t0 = time.perf_counter()
    try:
        result = await app.ainvoke(
            {
                "research_question": task["question"],
                "messages": [],
                "facts": [],
                "validated_ids": [],
                "tool_calls_count": 0,
                "validation_retry_count": 0,
                "phase": "plan",
            },
            config=config,
        )
        interrupted = bool((await app.aget_state(config)).next)
        stop_run_logger(
            result if isinstance(result, dict) else dict(result),
            task_id=task_id,
            thread_id=thread_id,
            interrupted=interrupted,
            terminal_state="hitl_interrupt" if interrupted else None,
        )
    except Exception as exc:
        crash = {"error": str(exc), "phase": "error"}
        stop_run_logger(
            crash,
            task_id=task_id,
            thread_id=thread_id,
            terminal_state="crash",
        )
        raise
    finally:
        elapsed = time.perf_counter() - t0
        print(f"  [{task_id}] finished in {elapsed:.1f}s - log: {log_path}")

    return trajectory_from_log(log_path, task_id)


async def run_and_grade(
    task: dict[str, Any],
    *,
    no_fetch: bool,
    evaluate_only: bool,
    pause_s: float,
) -> dict[str, Any]:
    task_id = task["id"]

    if evaluate_only:
        log_path = find_log_for_task(task_id)
        print(f"  [{task_id}] grading existing log: {log_path}")
        traj = trajectory_from_log(log_path, task_id)
        model_id = traj.model_id or "unknown"
    else:
        from agent.llm import resolve_llm_endpoint
        from agent.run_logger import log_file_path

        _, model_id, _ = resolve_llm_endpoint()
        print(f"  [{task_id}] running agent...")
        traj = await run_task(task, no_fetch=no_fetch)
        if pause_s > 0:
            await asyncio.sleep(pause_s)

    result = grade_task(task, traj)
    out_path = eval_result_path(model_id, task_id)
    save_eval_result(result, out_path)
    result["eval_path"] = str(out_path)
    status = "PASS" if result["passed"] else "FAIL"
    print(f"  [{task_id}] {status} score={result['score']} -> {out_path}")
    return result


async def run_batch(
    task_ids: list[str],
    *,
    no_fetch: bool,
    evaluate_only: bool,
    pause_s: float,
) -> list[dict[str, Any]]:
    tasks = _load_tasks()
    id_set = {t["id"] for t in tasks}
    for tid in task_ids:
        if tid not in id_set:
            raise KeyError(f"Unknown task: {tid}")

    results: list[dict[str, Any]] = []
    for tid in task_ids:
        task = _task_by_id(tasks, tid)
        try:
            r = await run_and_grade(
                task, no_fetch=no_fetch, evaluate_only=evaluate_only, pause_s=pause_s
            )
            results.append(r)
        except Exception as exc:
            model_id = "unknown"
            try:
                lp = find_log_for_task(tid)
                model_id = trajectory_from_log(lp, tid).model_id or "unknown"
            except Exception:
                pass
            err = {
                "task_id": tid,
                "passed": False,
                "score": 0,
                "error": str(exc),
                "graded_at": _now_iso(),
            }
            save_eval_result(err, eval_result_path(model_id, tid))
            results.append(err)
            print(f"  [{tid}] ERROR: {exc}")

    return results


def write_summary(results: list[dict[str, Any]], model_id: str) -> Path:
    summary = {
        "model_id": model_id,
        "graded_at": _now_iso(),
        "task_count": len(results),
        "passed_count": sum(1 for r in results if r.get("passed")),
        "mean_score": round(
            sum(r.get("score", 0) for r in results) / max(len(results), 1), 3
        ),
        "results": results,
    }
    path = RESULTS_DIR / f"eval_{_sanitize(model_id)}_summary.json"
    save_eval_result(summary, path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 5 eval runner + rule-based grader")
    parser.add_argument("--list", action="store_true", help="List tasks by category")
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Run and grade all tasks in eval/tasks.json",
    )
    parser.add_argument(
        "--run",
        nargs="+",
        metavar="TASK_ID",
        help="Run and grade specific task ids (e.g. lit-001 lit-002)",
    )
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Grade from existing logs/logs/log_{model}_{task_id}.json (no agent run)",
    )
    parser.add_argument("--no-fetch", action="store_true", help="Disable fetch MCP server")
    parser.add_argument(
        "--pause",
        type=float,
        default=float(os.getenv("EVAL_PAUSE_S", "0")),
        help="Seconds to pause between tasks (rate limits)",
    )
    args = parser.parse_args()

    if args.list:
        list_tasks(_load_tasks())
        return

    if args.run_all:
        task_ids = [t["id"] for t in _load_tasks()]
    elif args.run:
        task_ids = args.run
    else:
        parser.print_help()
        sys.exit(1)

    if args.evaluate_only and not args.run_all:
        model_id = "from_logs"
    else:
        from agent.llm import resolve_llm_endpoint

        _, model_id, _ = resolve_llm_endpoint()
    print(f"Model: {model_id}")
    print(f"Tasks: {len(task_ids)} | evaluate_only={args.evaluate_only}\n")

    results = asyncio.run(
        run_batch(
            task_ids,
            no_fetch=args.no_fetch,
            evaluate_only=args.evaluate_only,
            pause_s=args.pause,
        )
    )
    summary_path = write_summary(results, model_id)
    passed = sum(1 for r in results if r.get("passed"))
    print(f"\nSummary: {passed}/{len(results)} passed -> {summary_path}")


if __name__ == "__main__":
    main()
