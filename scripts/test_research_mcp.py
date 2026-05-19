"""Smoke-test custom MCP tools without LangGraph (direct Python calls)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

LAB5_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB5_ROOT))

from research_mcp.research_server.cache import RequestCache
from research_mcp.research_server.clients.arxiv import ArxivClient
from research_mcp.research_server.clients.semantic_scholar import SemanticScholarClient
from research_mcp.research_server.notes import ResearchNotesStore


def main() -> None:
    cache = RequestCache()
    arxiv = ArxivClient(cache)
    s2 = SemanticScholarClient(cache)
    notes = ResearchNotesStore()

    print("=== arxiv_get_paper (by id) ===")
    try:
        r = arxiv.get_paper("1706.03762")
        print(json.dumps(r, indent=2)[:600])
        print("\n=== semantic_scholar_paper (ARXIV) ===")
        s2r = s2.paper("ARXIV:1706.03762")
        print(json.dumps({k: s2r.get(k) for k in ("paperId", "title", "year", "from_cache")}, indent=2))
    except Exception as e:
        print("arxiv/S2 skipped (rate limit or network):", e)

    print("\n=== research_note_save ===")
    note = notes.append(
        topic="lab5-smoke",
        content="Test note from smoke script",
        paper_ids=["1706.03762"],
        tags=["smoke"],
    )
    print(json.dumps(note, indent=2))

    print("\n=== cache_stats ===")
    print(json.dumps(cache.stats(), indent=2))


if __name__ == "__main__":
    main()
