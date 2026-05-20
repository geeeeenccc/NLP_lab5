"""
Custom MCP server — Track A (Scientific literature research).

Run as a separate process (stdio) from lab5/:
  py research_mcp/research_server/server.py

Requires: pip install -r lab5/requirements-lab5.txt
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

# Allow: py research_mcp/research_server/server.py
_LAB5_ROOT = Path(__file__).resolve().parents[2]
if str(_LAB5_ROOT) not in sys.path:
    sys.path.insert(0, str(_LAB5_ROOT))

from mcp.server.fastmcp import FastMCP

from research_mcp.research_server.cache import RequestCache
from research_mcp.research_server.clients.arxiv import ArxivClient, normalize_arxiv_id
from research_mcp.research_server.clients.semantic_scholar import SemanticScholarClient
from research_mcp.research_server.notes import ResearchNotesStore

mcp = FastMCP(
    "research-literature",
    instructions=(
        "Tools for scientific literature research: arXiv and Semantic Scholar search, "
        "paper lookups, citations (incoming) and references (bibliography), validation, "
        "local notes, cache stats. "
        "Use semantic_scholar_search for topic discovery and citation-ranked lists; "
        "arxiv alone cannot rank by global citation count. "
        "Always prefer tool results over memory for paper ids and citations."
    ),
)

_cache = RequestCache()
_arxiv = ArxivClient(_cache)
_s2 = SemanticScholarClient(_cache)
_notes = ResearchNotesStore()


@mcp.tool()
def arxiv_search(
    query: str,
    max_results: int = 10,
    start: int = 0,
    sort_by: str = "relevance",
) -> str:
    """
    Search arXiv for papers matching a query (title/abstract/all fields).

    Args:
        query: arXiv search query, e.g. 'ti:"transformer" AND cat:cs.CL' or 'all:RLHF'.
        max_results: Number of results (1–50).
        start: Pagination offset.
        sort_by: One of relevance, lastUpdatedDate, submittedDate.

    Returns:
        JSON with papers: arxiv_id, title, abstract, published, authors, doi, url.
    """
    try:
        result = _arxiv.search(query=query, max_results=max_results, start=start, sort_by=sort_by)
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": "arxiv_search_failed", "message": str(e), "query": query})


@mcp.tool()
def arxiv_get_paper(arxiv_id: str) -> str:
    """
    Fetch metadata for a single arXiv paper by id (e.g. 1706.03762 or arxiv:1706.03762).

    Returns:
        JSON with found, paper fields, from_cache flag.
    """
    try:
        result = _arxiv.get_paper(arxiv_id)
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": "arxiv_get_paper_failed", "message": str(e), "arxiv_id": arxiv_id})


@mcp.tool()
def semantic_scholar_search(
    query: str,
    limit: int = 10,
    year: str | int | None = None,
    min_citation_count: int | None = None,
    sort_by: str = "citationCount",
) -> str:
    """
    Search Semantic Scholar by natural-language query (topic, method, author phrases).

    Use for discovery and ranking — especially 'most cited', year filters, broad topics.
    arXiv search alone does not provide global citation counts.

    Args:
        query: Free-text search, e.g. 'encoder-decoder machine translation'.
        limit: Max papers to return (1–100), sorted by sort_by.
        year: Optional year filter, e.g. 2023 or '2020-2024'.
        min_citation_count: Optional minimum citations filter.
        sort_by: 'citationCount' (default, descending) or 'relevance' (API order).

    Returns:
        JSON with papers (paperId, title, year, citationCount, externalIds, abstract snippet).
    """
    try:
        result = _s2.search(
            query=query,
            limit=limit,
            year=year,
            min_citation_count=min_citation_count,
            sort_by=sort_by,
        )
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        return json.dumps(
            {"error": "s2_search_failed", "message": str(e), "query": query},
            ensure_ascii=False,
        )


@mcp.tool()
def semantic_scholar_paper(paper_id: str) -> str:
    """
    Look up a paper in Semantic Scholar by id.

    paper_id can be: Semantic Scholar paperId, DOI:..., ARXIV:..., CorpusId:..., etc.

    Returns:
        JSON paper record or found=false on 404.
    """
    try:
        result = _s2.paper(paper_id)
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": "s2_paper_failed", "message": str(e), "paper_id": paper_id})


@mcp.tool()
def semantic_scholar_citations(paper_id: str, limit: int = 20) -> str:
    """
    List papers that cite the given paper (incoming citations: who cites this paper).

    Returns:
        JSON with citation entries from Semantic Scholar.
    """
    try:
        result = _s2.citations(paper_id, limit=limit)
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": "s2_citations_failed", "message": str(e), "paper_id": paper_id})


@mcp.tool()
def semantic_scholar_references(paper_id: str, limit: int = 20) -> str:
    """
    List papers in the bibliography of the given paper (outgoing references: what this paper cites).

    Returns:
        JSON with reference entries from Semantic Scholar.
    """
    try:
        result = _s2.references(paper_id, limit=limit)
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": "s2_references_failed", "message": str(e), "paper_id": paper_id})


def _coerce_citation_id_list(
    citation_ids: list[str] | None,
    ids: list[str] | str | None = None,
) -> list[str]:
    """Accept citation_ids or legacy alias ids (including JSON string)."""
    raw = citation_ids
    if not raw:
        raw = ids
    if raw is None:
        return []
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except json.JSONDecodeError:
                pass
        return [s] if s else []
    return [str(x).strip() for x in raw if str(x).strip()]


@mcp.tool()
def validate_citation_ids(
    citation_ids: list[str] | None = None,
    ids: list[str] | str | None = None,
) -> str:
    """
    Verify that each citation id exists via arXiv or Semantic Scholar (anti-hallucination).

    Accepts arXiv ids, 'ARXIV:...', 'DOI:...', or raw Semantic Scholar paperIds.
    Prefer parameter citation_ids (list of strings). Alias ids is accepted for compatibility.

    Returns:
        JSON list of {id, valid, source, title?, error?} per id.
    """
    id_list = _coerce_citation_id_list(citation_ids, ids)
    results: list[dict[str, Any]] = []
    for raw in id_list:
        cid = (raw or "").strip()
        if not cid:
            results.append({"id": raw, "valid": False, "error": "empty_id"})
            continue

        if cid.upper().startswith("ARXIV:") or re.match(r"^\d{4}\.\d{4,5}(v\d+)?$", cid):
            aid = normalize_arxiv_id(cid)
            try:
                r = _arxiv.get_paper(aid)
                valid = r.get("found", False)
                title = (r.get("paper") or {}).get("title") if valid else None
                results.append({"id": cid, "valid": valid, "source": "arxiv", "title": title})
                continue
            except Exception as e:
                results.append({"id": cid, "valid": False, "source": "arxiv", "error": str(e)})
                continue

        try:
            r = _s2.paper(cid)
            valid = r.get("found", True) and r.get("status") != 404 and "paperId" in r
            title = r.get("title") if valid else None
            results.append({"id": cid, "valid": valid, "source": "semantic_scholar", "title": title})
        except Exception as e:
            results.append({"id": cid, "valid": False, "source": "semantic_scholar", "error": str(e)})

    return json.dumps({"results": results, "valid_count": sum(1 for x in results if x.get("valid"))})


@mcp.tool()
def research_note_save(
    topic: str,
    content: str,
    paper_ids: list[str] | None = None,
    tags: list[str] | None = None,
) -> str:
    """
    Save a structured local research note (bookkeeping / agent scratchpad).

    Side effect: writes a JSON file under .data/research_notes/.
    """
    try:
        record = _notes.append(topic=topic, content=content, paper_ids=paper_ids, tags=tags)
        return json.dumps({"ok": True, "note": record}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"ok": False, "error": str(e)})


@mcp.tool()
def research_note_list(topic_prefix: str = "", limit: int = 20) -> str:
    """
    List saved research notes, optionally filtered by topic prefix.
    """
    try:
        prefix = topic_prefix.strip() or None
        result = _notes.list_notes(topic_prefix=prefix, limit=limit)
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
def cache_stats() -> str:
    """
    Return statistics for the HTTP response cache (entries, size, TTL).

    Read-only; no side effects.
    """
    return json.dumps(_cache.stats(), ensure_ascii=False)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
