"""Unit tests — Semantic Scholar client (cached / mocked)."""

from __future__ import annotations

import json

from research_mcp.research_server.cache import RequestCache
from research_mcp.research_server.clients.semantic_scholar import SemanticScholarClient, S2_BASE


def test_search_sorts_by_citation_count(temp_cache: RequestCache):
    url = f"{S2_BASE}/paper/search"
    params = {
        "query": "encoder decoder",
        "limit": 6,
        "fields": (
            "paperId,externalIds,title,abstract,year,citationCount,"
            "referenceCount,url,publicationDate,venue"
        ),
        "year": "2023",
    }
    body = {
        "total": 2,
        "offset": 0,
        "data": [
            {"paperId": "low", "title": "Low", "year": 2023, "citationCount": 10},
            {"paperId": "high", "title": "High", "year": 2023, "citationCount": 999},
        ],
    }
    temp_cache.set("GET", url, params, body)

    client = SemanticScholarClient(temp_cache)
    result = client.search("encoder decoder", limit=2, year=2023, sort_by="citationCount")

    assert result["count"] == 2
    assert result["papers"][0]["paperId"] == "high"
    assert result["papers"][1]["paperId"] == "low"
    assert result["from_cache"] is True


def test_search_respects_limit_after_sort(temp_cache: RequestCache):
    url = f"{S2_BASE}/paper/search"
    params = {
        "query": "topic",
        "limit": 6,
        "fields": (
            "paperId,externalIds,title,abstract,year,citationCount,"
            "referenceCount,url,publicationDate,venue"
        ),
    }
    papers = [
        {"paperId": f"p{i}", "title": f"T{i}", "citationCount": i * 10, "year": 2023}
        for i in range(5)
    ]
    temp_cache.set("GET", url, params, {"total": 5, "data": papers})

    client = SemanticScholarClient(temp_cache)
    result = client.search("topic", limit=2, sort_by="citationCount")

    assert result["count"] == 2
    assert result["papers"][0]["paperId"] == "p4"
