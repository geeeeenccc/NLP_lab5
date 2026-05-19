"""Integration tests — MCP research server over stdio (cached arXiv, no HTTP)."""

from __future__ import annotations

import pytest

from tests.mcp_stdio import call_tool, list_tool_names


@pytest.mark.slow
def test_mcp_lists_at_least_eight_tools(lab5_root, shared_cache):
    names = set(list_tool_names(lab5_root))
    expected = {
        "arxiv_search",
        "arxiv_get_paper",
        "semantic_scholar_search",
        "semantic_scholar_paper",
        "semantic_scholar_citations",
        "validate_citation_ids",
        "research_note_save",
        "research_note_list",
        "cache_stats",
    }
    assert expected.issubset(names), f"missing: {expected - names}"


@pytest.mark.slow
def test_arxiv_get_paper_via_mcp_cached(lab5_root, shared_cache):
    data = call_tool(lab5_root, "arxiv_get_paper", {"arxiv_id": "1706.03762"})
    assert data["found"] is True
    assert data["from_cache"] is True
    assert "Attention" in data["paper"]["title"]


@pytest.mark.slow
def test_validate_citation_ids_valid_and_invalid(lab5_root, shared_cache):
    data = call_tool(
        lab5_root,
        "validate_citation_ids",
        {"citation_ids": ["1706.03762", "9999.99999"]},
    )
    by_id = {r["id"]: r for r in data["results"]}
    assert by_id["1706.03762"]["valid"] is True
    assert by_id["9999.99999"]["valid"] is False
    assert data["valid_count"] == 1


@pytest.mark.slow
def test_research_note_save_and_list(lab5_root, shared_cache):
    saved = call_tool(
        lab5_root,
        "research_note_save",
        {
            "topic": "pytest-mcp",
            "content": "integration test note",
            "paper_ids": ["1706.03762"],
            "tags": ["test"],
        },
    )
    assert saved["ok"] is True
    note_id = saved["note"]["id"]

    listed = call_tool(
        lab5_root, "research_note_list", {"topic_prefix": "pytest-mcp", "limit": 5}
    )
    assert listed["count"] >= 1
    assert note_id in [n["id"] for n in listed["notes"]]


@pytest.mark.slow
def test_cache_stats(lab5_root, shared_cache):
    data = call_tool(lab5_root, "cache_stats", {})
    assert data["entries"] >= 1
    assert "cache_dir" in data
