"""Shared helpers for Lab 5 tests."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlencode

from research_mcp.research_server.cache import RequestCache
from research_mcp.research_server.clients.arxiv import ARXIV_API, normalize_arxiv_id

ATTENTION_PAPER = {
    "arxiv_id": "1706.03762",
    "title": "Attention Is All You Need",
    "abstract": "We propose the Transformer architecture.",
    "published": "2017-06-12",
    "authors": ["Vaswani et al."],
    "doi": None,
    "url": "https://arxiv.org/abs/1706.03762",
}


def seed_arxiv_not_found(cache: RequestCache, arxiv_id: str = "9999.99999") -> None:
    """Cache empty search result (no HTTP for unknown ids)."""
    aid = normalize_arxiv_id(arxiv_id)
    params = {
        "search_query": f"id:{aid}",
        "start": 0,
        "max_results": 1,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    url = f"{ARXIV_API}?{urlencode(params)}"
    cache.set(
        "GET",
        url,
        None,
        {"query": f"id:{aid}", "count": 0, "papers": [], "from_cache": False},
    )


def seed_arxiv_paper(
    cache: RequestCache,
    arxiv_id: str = "1706.03762",
    paper: dict | None = None,
) -> None:
    """Pre-fill disk cache so arxiv_get_paper / validate work without HTTP."""
    aid = normalize_arxiv_id(arxiv_id)
    paper = paper or {**ATTENTION_PAPER, "arxiv_id": aid}
    params = {
        "search_query": f"id:{aid}",
        "start": 0,
        "max_results": 1,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    url = f"{ARXIV_API}?{urlencode(params)}"
    cache.set(
        "GET",
        url,
        None,
        {"query": f"id:{aid}", "count": 1, "papers": [paper], "from_cache": False},
    )


def parse_mcp_json(result) -> dict:
    """Parse MCP CallToolResult content blocks to dict."""
    if hasattr(result, "content") and result.content:
        block = result.content[0]
        text = block.text if hasattr(block, "text") else str(block)
        return json.loads(text)
    if isinstance(result, str):
        return json.loads(result)
    raise ValueError(f"Unexpected MCP result: {result!r}")
