"""Trajectory logging for eval / debugging (Assignment #5)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.config import LAB5_ROOT

TRAJECTORY_DIR = LAB5_ROOT / ".data" / "trajectories"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def log_run(
    thread_id: str,
    question: str,
    result: dict[str, Any],
    *,
    interrupted: bool = False,
) -> Path:
    """Append one JSONL record per agent run."""
    TRAJECTORY_DIR.mkdir(parents=True, exist_ok=True)
    path = TRAJECTORY_DIR / f"{thread_id}.jsonl"
    record = {
        "ts": _now_iso(),
        "thread_id": thread_id,
        "question": question,
        "interrupted": interrupted,
        "phase": result.get("phase"),
        "tool_calls_count": result.get("tool_calls_count", 0),
        "facts_count": len(result.get("facts", [])),
        "validated_ids": result.get("validated_ids", []),
        "final_answer": result.get("final_answer"),
        "plan": result.get("plan"),
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def load_trajectories(thread_id: str) -> list[dict]:
    path = TRAJECTORY_DIR / f"{thread_id}.jsonl"
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows
