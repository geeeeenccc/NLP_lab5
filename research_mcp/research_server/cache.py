"""Disk cache keyed by HTTP request (method + URL + params), not by eval task id."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent.parent / ".cache" / "research_mcp"
DEFAULT_TTL_SECONDS = 7 * 24 * 3600  # 7 days


def _cache_key(method: str, url: str, params: dict[str, Any] | None) -> str:
    payload = json.dumps(
        {"method": method.upper(), "url": url, "params": params or {}},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class RequestCache:
    def __init__(
        self,
        cache_dir: Path | None = None,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
    ) -> None:
        self.cache_dir = cache_dir or DEFAULT_CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = ttl_seconds

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, method: str, url: str, params: dict[str, Any] | None) -> dict[str, Any] | None:
        key = _cache_key(method, url, params)
        path = self._path(key)
        if not path.exists():
            return None
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        if time.time() - record.get("stored_at", 0) > self.ttl_seconds:
            path.unlink(missing_ok=True)
            return None
        return record.get("body")

    def set(self, method: str, url: str, params: dict[str, Any] | None, body: dict[str, Any]) -> None:
        key = _cache_key(method, url, params)
        record = {"stored_at": time.time(), "body": body}
        self._path(key).write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")

    def stats(self) -> dict[str, Any]:
        files = list(self.cache_dir.glob("*.json"))
        total_bytes = sum(f.stat().st_size for f in files if f.is_file())
        return {
            "entries": len(files),
            "cache_dir": str(self.cache_dir),
            "ttl_seconds": self.ttl_seconds,
            "total_bytes": total_bytes,
        }
