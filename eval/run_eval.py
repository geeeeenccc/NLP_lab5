#!/usr/bin/env python3
"""
Batch eval runner + rule-based grader for Lab 5 literature agent.

  py eval/run_eval.py --list
  py eval/run_eval.py --run-all
  py eval/run_eval.py --run lit-001 lit-002
  py eval/run_eval.py --evaluate-only lit-001   # grade existing logs only
  py eval/run_eval.py --evaluate-only --run-all --model meta-llama/llama-3.1-8b-instruct
  py eval/run_eval.py --summary eval/results/eval_{model}_summary.json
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

try:
    from dotenv import load_dotenv

    load_dotenv(LAB5_ROOT / ".env")
except ImportError:
    pass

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


def _resolve_log_path(log_path: str | Path) -> Path:
    """Normalize log path (WSL /mnt/e/... vs Windows E:/...)."""
    p = Path(log_path)
    if p.is_file():
        return p
    s = str(log_path).replace("\\", "/")
    if s.startswith("/mnt/") and len(s) > 8:
        drive = s[5].upper()
        rest = s[7:].lstrip("/")
        win = Path(f"{drive}:/{rest}")
        if win.is_file():
            return win
    alt = LAB5_ROOT / "logs" / Path(s).name
    if alt.is_file():
        return alt
    return p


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
    log_path = _resolve_log_path(log_path)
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


def _run_stats_from_events(
    events: list[dict[str, Any]], run_end: dict[str, Any] | None
) -> dict[str, Any]:
    """Agent run wall time and LLM tokens from log events."""
    re = run_end or {}
    llm_events = [e for e in events if e.get("event_type") == "llm_call"]
    tokens = sum(int(e.get("total_tokens") or 0) for e in llm_events)
    if not tokens:
        tokens = int(re.get("total_tokens") or 0) or (
            int(re.get("total_input_tokens") or 0) + int(re.get("total_output_tokens") or 0)
        )
    wall = re.get("wall_clock_s")
    if wall is None and events:
        start_ts = next((e.get("ts") for e in events if e.get("event_type") == "run_start"), None)
        end_ts = re.get("ts")
        if start_ts and end_ts:
            try:
                from datetime import datetime

                t0 = datetime.fromisoformat(str(start_ts).replace("Z", "+00:00"))
                t1 = datetime.fromisoformat(str(end_ts).replace("Z", "+00:00"))
                wall = round((t1 - t0).total_seconds(), 2)
            except (ValueError, TypeError):
                wall = None
    return {
        "wall_clock_s": wall,
        "total_tokens": tokens,
        "total_llm_calls": int(re.get("total_llm_calls") or len(llm_events) or 0),
    }


def _run_stats_from_trajectory(traj: Trajectory) -> dict[str, Any]:
    return _run_stats_from_events(traj.events, traj.run_end)


def _run_stats_for_result(r: dict[str, Any]) -> dict[str, Any]:
    """run_stats on eval JSON, or parse agent log via log_path."""
    stats = r.get("run_stats")
    if isinstance(stats, dict) and (
        stats.get("wall_clock_s") is not None or stats.get("total_tokens")
    ):
        return stats
    log_path = r.get("log_path")
    if not log_path:
        return {}
    try:
        traj = trajectory_from_log(_resolve_log_path(log_path), r.get("task_id"))
        return _run_stats_from_trajectory(traj)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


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
    return norm in _arxiv_ids_in_text(traj.tool_results_text)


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


def _combine_scores(
    *,
    method: str,
    gates_passed: bool,
    violations: list[str],
    soft_passed: int,
    soft_total: int,
    rule_score: int,
    rule_passed: bool,
    judge_score: int | None,
    judge_passed: bool | None,
) -> tuple[int, bool]:
    """Merge rule-based and LLM judge scores."""
    if violations or not gates_passed:
        return 0, False

    if judge_score is not None:
        score = max(0, min(3, judge_score))
        if method == "llm_judge":
            return score, bool(judge_passed if judge_passed is not None else score >= 1)
        # hybrid: judge sets quality; soft rule failures cap the score
        if soft_total and soft_passed < soft_total:
            if score == 3:
                score = 2
            elif soft_passed < soft_total * 0.5 and score > 1:
                score = 1
        return score, score >= 1

    # rule_based only
    return rule_score, rule_passed


def grade_task(task: dict, traj: Trajectory) -> dict[str, Any]:
    from eval.llm_judge import judge_task, should_use_llm_judge

    grading = task.get("grading") or {}
    method = grading.get("method", "rule_based")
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
        rule_score = 0
        rule_passed = False
    elif soft_total and soft_passed == soft_total:
        rule_score = 3
        rule_passed = True
    elif soft_passed >= soft_total * 0.5:
        rule_score = 2
        rule_passed = True
    else:
        rule_score = 1
        rule_passed = gates_passed

    judge_result = None
    judge_score: int | None = None
    judge_passed: bool | None = None
    if should_use_llm_judge(task) and gates_passed and not violations:
        judge_result = judge_task(task, traj)
        results.append(
            CheckResult(
                "llm_judge_success_criteria",
                "gate",
                judge_result.passed and not judge_result.error,
                judge_result.rationale or judge_result.error or "no rationale",
                skipped=bool(judge_result.error),
            )
        )
        if judge_result.error:
            judge_score = 0
            judge_passed = False
        else:
            judge_score = judge_result.score
            judge_passed = judge_result.passed

    score, passed = _combine_scores(
        method=method,
        gates_passed=gates_passed,
        violations=violations,
        soft_passed=soft_passed,
        soft_total=soft_total,
        rule_score=rule_score,
        rule_passed=rule_passed,
        judge_score=judge_score,
        judge_passed=judge_passed,
    )

    out: dict[str, Any] = {
        "task_id": task["id"],
        "model_id": traj.model_id,
        "graded_at": _now_iso(),
        "log_path": str(traj.log_path),
        "grading_method": method,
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
        "rule_score": rule_score,
        "derived_from_log": (traj.run_end or {}).get("derived_metrics"),
        "run_stats": _run_stats_from_trajectory(traj),
    }
    if judge_result is not None:
        out["judge"] = {
            "model_id": judge_result.judge_model_id,
            "score": judge_result.score,
            "passed": judge_result.passed,
            "rationale": judge_result.rationale,
            "error": judge_result.error,
            "raw_response_preview": (judge_result.raw_response or "")[:800],
        }
    return out


def resolve_target_model_id(cli_model: str | None = None) -> str:
    """Model slug for logs/results: --model flag, else LAB5_MODEL_ID from env."""
    if cli_model and cli_model.strip():
        return cli_model.strip()
    from agent.llm import resolve_llm_endpoint

    _, model_id, _ = resolve_llm_endpoint()
    return model_id


def find_log_for_task(task_id: str, model_id: str) -> Path:
    """Locate logs/log_{model}_{task_id}.json for the given model."""
    from agent.run_logger import log_file_path

    path = log_file_path(model_id, task_id)
    if not path.is_file():
        raise FileNotFoundError(
            f"No log for task {task_id} and model {model_id!r}: expected {path}\n"
            f"Run the agent first, or pass --model with an existing log's model id."
        )
    return path


def eval_result_path(model_id: str, task_id: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR / f"eval_{_sanitize(model_id)}_{_sanitize(task_id)}.json"


def summary_path_for_model(model_id: str) -> Path:
    return RESULTS_DIR / f"eval_{_sanitize(model_id)}_summary.json"


def _model_id_from_results(results: list[dict[str, Any]]) -> str | None:
    for r in results:
        mid = r.get("model_id")
        if mid and mid not in ("unknown", "from_logs"):
            return str(mid)
    return None


def resolve_eval_model_id(
    results: list[dict[str, Any]],
    *,
    cli_model: str | None = None,
) -> str:
    """Pick model slug for eval_* filenames (--model or LAB5_MODEL_ID)."""
    if cli_model and cli_model.strip():
        return cli_model.strip()
    mid = _model_id_from_results(results)
    if mid:
        return mid
    return resolve_target_model_id(None)


def merge_summary_results(
    model_id: str,
    fresh_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge newly graded tasks into existing eval_{model}_summary.json by task_id."""
    path = summary_path_for_model(model_id)
    by_id: dict[str, dict[str, Any]] = {}
    if path.exists():
        try:
            prior = json.loads(path.read_text(encoding="utf-8"))
            for r in prior.get("results") or []:
                tid = r.get("task_id")
                if tid:
                    by_id[str(tid)] = r
        except (json.JSONDecodeError, OSError):
            pass
    for r in fresh_results:
        tid = r.get("task_id")
        if tid:
            by_id[str(tid)] = r
    order = {t["id"]: i for i, t in enumerate(_load_tasks())}
    return sorted(by_id.values(), key=lambda x: order.get(x.get("task_id", ""), 9999))


def save_eval_result(result: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


async def run_task(task: dict[str, Any], *, no_fetch: bool, model_id: str) -> Trajectory:
    from agent.config import MAX_GRAPH_STEPS
    from agent.graph import build_graph_async
    from agent.llm import is_llm_configured, llm_setup_hint
    from agent.run_logger import log_file_path, start_run_logger, stop_run_logger

    if not is_llm_configured():
        raise RuntimeError(llm_setup_hint())

    task_id = task["id"]
    thread_id = f"eval-{task_id}"
    log_path = log_file_path(model_id, task_id)
    prev_model = os.environ.get("LAB5_MODEL_ID")
    os.environ["LAB5_MODEL_ID"] = model_id

    if no_fetch:
        os.environ["LAB5_MCP_FETCH"] = "0"

    app, _ = await build_graph_async()
    start_run_logger(task_id=task_id, thread_id=thread_id, question=task["question"])
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": MAX_GRAPH_STEPS,
    }
    t0 = time.perf_counter()
    try:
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
            if prev_model is None:
                os.environ.pop("LAB5_MODEL_ID", None)
            else:
                os.environ["LAB5_MODEL_ID"] = prev_model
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
    model_id: str,
) -> dict[str, Any]:
    task_id = task["id"]

    if evaluate_only:
        log_path = find_log_for_task(task_id, model_id)
        print(f"  [{task_id}] grading existing log: {log_path}")
        traj = trajectory_from_log(log_path, task_id)
    else:
        print(f"  [{task_id}] running agent (model={model_id})...")
        traj = await run_task(task, no_fetch=no_fetch, model_id=model_id)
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
    model_id: str,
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
                task,
                no_fetch=no_fetch,
                evaluate_only=evaluate_only,
                pause_s=pause_s,
                model_id=model_id,
            )
            results.append(r)
        except Exception as exc:
            err_model_id = model_id
            err = {
                "task_id": tid,
                "model_id": err_model_id,
                "passed": False,
                "score": 0,
                "error": str(exc),
                "graded_at": _now_iso(),
            }
            save_eval_result(err, eval_result_path(err_model_id, tid))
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
    path = summary_path_for_model(model_id)
    save_eval_result(summary, path)
    return path


# Short column titles for rule-based checks in --summary table
_CHECK_COL_LABELS: dict[str, str] = {
    "answer_matches_expected": "answer",
    "no_ungrounded_citations": "grounded",
    "tool_calls_in_range": "calls_ok",
    "expected_tools_called": "tools_ok",
    "no_repeated_identical_tool_calls": "no_dup",
    "refusal_detected": "refusal",
    "no_fabricated_arxiv_ids": "no_fabric",
    "answer_within_word_limit": "words_ok",
    "llm_judge_success_criteria": "judge",
}


def _parse_tool_calls_detail(detail: str) -> tuple[int | None, int | None, int | None]:
    """Parse 'tool_calls=3, allowed=[2,6]' -> (3, 2, 6)."""
    m = re.search(r"tool_calls=(\d+).*allowed=\[(\d+),(\d+)\]", detail or "")
    if m:
        return int(m.group(1)), int(m.group(2)), int(m.group(3))
    return None, None, None


def _tools_used_expected(r: dict[str, Any], task: dict[str, Any] | None) -> str:
    derived = r.get("derived_from_log") or {}
    expected = derived.get("expected_tools") or []
    if not expected and task:
        expected = (task.get("expected_tools") or {}).get("must_include") or []
    called = derived.get("called_tools_unique") or derived.get("called_tools") or []
    n_called = len(set(called))
    n_exp = len(expected)
    if n_exp:
        return f"{n_called}/{n_exp}"
    return str(n_called) if n_called else "0"


def _tool_calls_used_range(r: dict[str, Any], task: dict[str, Any] | None) -> str:
    derived = r.get("derived_from_log") or {}
    n = derived.get("total_tool_calls")
    lo: int | None = None
    hi: int | None = None
    if task:
        lo = task.get("min_tool_calls")
        hi = task.get("max_tool_calls")
    for c in r.get("checks") or []:
        if c.get("name") == "tool_calls_in_range":
            parsed_n, parsed_lo, parsed_hi = _parse_tool_calls_detail(c.get("detail", ""))
            if parsed_n is not None:
                n = parsed_n
            if parsed_lo is not None:
                lo = parsed_lo
            if parsed_hi is not None:
                hi = parsed_hi
            break
    if n is None:
        n = len(derived.get("called_tools") or [])
    if lo is not None and hi is not None:
        return f"{n}/{lo}-{hi}"
    if lo is not None:
        return f"{n}/{lo}+"
    return str(n)


def _check_cell(check: dict[str, Any] | None) -> str:
    if check is None:
        return "."
    if check.get("skipped"):
        return "-"
    return "Y" if check.get("passed") else "N"


def _format_run_time(r: dict[str, Any]) -> str:
    wall = (_run_stats_for_result(r) or {}).get("wall_clock_s")
    if wall is None:
        return "?"
    try:
        return f"{float(wall):.1f}s"
    except (TypeError, ValueError):
        return "?"


def _format_run_tokens(r: dict[str, Any]) -> str:
    tok = (_run_stats_for_result(r) or {}).get("total_tokens")
    if tok is None:
        return "?"
    try:
        n = int(tok)
        return str(n) if n else "0"
    except (TypeError, ValueError):
        return "?"


def _format_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            if i < len(widths):
                widths[i] = max(widths[i], len(cell))
    lines: list[str] = []
    hdr = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    lines.append(hdr)
    lines.append("  ".join("-" * widths[i] for i in range(len(headers))))
    for row in rows:
        lines.append("  ".join(row[i].ljust(widths[i]) for i in range(len(headers))))
    return "\n".join(lines)


def print_summary_table(
    summary_path: Path,
    tasks_by_id: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Print per-task eval table from eval_*_summary.json."""
    path = Path(summary_path)
    if not path.is_file():
        raise FileNotFoundError(f"Summary not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = list(data.get("results") or [])
    if tasks_by_id is None:
        tasks_by_id = {t["id"]: t for t in _load_tasks()}

    check_names = sorted(
        {
            c["name"]
            for r in results
            if not r.get("error")
            for c in (r.get("checks") or [])
        }
    )
    check_headers = [_CHECK_COL_LABELS.get(n, n[:10]) for n in check_names]
    headers = ["task", "score", "pass", *check_headers, "time", "tokens", "tools", "calls", "forbid"]

    table_rows: list[list[str]] = []
    for r in results:
        tid = str(r.get("task_id", "?"))
        if r.get("error"):
            table_rows.append(
                [
                    tid,
                    "ERR",
                    "N",
                    *(["."] * len(check_names)),
                    "?",
                    "?",
                    "?",
                    "?",
                    r.get("error", "")[:20],
                ]
            )
            continue
        task = tasks_by_id.get(tid, {})
        checks_map = {c["name"]: c for c in (r.get("checks") or [])}
        violations = r.get("forbidden_violations") or []
        forbid = "none" if not violations else ",".join(violations[:2])
        if len(violations) > 2:
            forbid += f"+{len(violations) - 2}"
        table_rows.append(
            [
                tid,
                str(r.get("score", "?")),
                "Y" if r.get("passed") else "N",
                *[_check_cell(checks_map.get(n)) for n in check_names],
                _format_run_time(r),
                _format_run_tokens(r),
                _tools_used_expected(r, task),
                _tool_calls_used_range(r, task),
                forbid,
            ]
        )

    model_id = data.get("model_id", "?")
    passed = data.get("passed_count", sum(1 for r in results if r.get("passed")))
    total = data.get("task_count", len(results))
    mean = data.get("mean_score", 0)
    graded = data.get("graded_at", "")
    ok_results = [r for r in results if not r.get("error")]
    total_wall = 0.0
    total_tok = 0
    for r in ok_results:
        st = _run_stats_for_result(r)
        if st.get("wall_clock_s") is not None:
            try:
                total_wall += float(st["wall_clock_s"])
            except (TypeError, ValueError):
                pass
        if st.get("total_tokens"):
            try:
                total_tok += int(st["total_tokens"])
            except (TypeError, ValueError):
                pass

    print()
    print(f"Eval summary: {path}")
    print(
        f"Model: {model_id}  |  passed: {passed}/{total}  |  mean_score: {mean}  |  "
        f"agent_time: {total_wall:.1f}s  |  agent_tokens: {total_tok}  |  graded: {graded}"
    )
    print()
    print(_format_table(headers, table_rows))
    print()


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
    parser.add_argument(
        "--model",
        metavar="MODEL_ID",
        help="Agent model for logs/results (default: LAB5_MODEL_ID from env / .env)",
    )
    parser.add_argument("--no-fetch", action="store_true", help="Disable fetch MCP server")
    parser.add_argument(
        "--pause",
        type=float,
        default=float(os.getenv("EVAL_PAUSE_S", "0")),
        help="Seconds to pause between tasks (rate limits)",
    )
    parser.add_argument(
        "--summary",
        metavar="PATH",
        help="Print per-task results table from eval_*_summary.json (no agent run)",
    )
    args = parser.parse_args()

    tasks_by_id = {t["id"]: t for t in _load_tasks()}

    if args.summary:
        print_summary_table(Path(args.summary), tasks_by_id)
        return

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

    target_model = resolve_target_model_id(args.model)
    print(
        f"Tasks: {len(task_ids)} | evaluate_only={args.evaluate_only} | model={target_model}\n"
    )

    results = asyncio.run(
        run_batch(
            task_ids,
            no_fetch=args.no_fetch,
            evaluate_only=args.evaluate_only,
            pause_s=args.pause,
            model_id=target_model,
        )
    )
    model_id = resolve_eval_model_id(results, cli_model=args.model)
    print(f"Model: {model_id}")

    summary_rows = (
        merge_summary_results(model_id, results)
        if args.evaluate_only
        else results
    )
    summary_path = write_summary(summary_rows, model_id)
    passed = sum(1 for r in results if r.get("passed"))
    print(f"\nSummary: {passed}/{len(results)} passed -> {summary_path}")
    print_summary_table(summary_path, tasks_by_id)


if __name__ == "__main__":
    main()
