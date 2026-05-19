"""Local structured research notes (bookkeeping, separate from API cache)."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

DEFAULT_NOTES_DIR = Path(__file__).resolve().parent.parent.parent / ".data" / "research_notes"


class ResearchNotesStore:
    def __init__(self, notes_dir: Path | None = None) -> None:
        self.notes_dir = notes_dir or DEFAULT_NOTES_DIR
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.notes_dir / "index.json"
        if not self.index_path.exists():
            self.index_path.write_text("[]", encoding="utf-8")

    def _load_index(self) -> list[dict[str, Any]]:
        try:
            return json.loads(self.index_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []

    def _save_index(self, index: list[dict[str, Any]]) -> None:
        self.index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")

    def append(
        self,
        topic: str,
        content: str,
        paper_ids: list[str] | None = None,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        note_id = str(uuid.uuid4())
        record = {
            "id": note_id,
            "topic": topic.strip(),
            "content": content.strip(),
            "paper_ids": paper_ids or [],
            "tags": tags or [],
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        path = self.notes_dir / f"{note_id}.json"
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        index = self._load_index()
        index.append({"id": note_id, "topic": record["topic"], "created_at": record["created_at"]})
        self._save_index(index)
        return record

    def list_notes(self, topic_prefix: str | None = None, limit: int = 50) -> dict[str, Any]:
        index = self._load_index()
        if topic_prefix:
            prefix = topic_prefix.lower()
            index = [e for e in index if e.get("topic", "").lower().startswith(prefix)]
        index = sorted(index, key=lambda x: x.get("created_at", ""), reverse=True)[:limit]
        notes = []
        for entry in index:
            path = self.notes_dir / f"{entry['id']}.json"
            if path.exists():
                notes.append(json.loads(path.read_text(encoding="utf-8")))
        return {"count": len(notes), "notes": notes}
