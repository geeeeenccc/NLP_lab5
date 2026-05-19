"""Semantic Scholar Graph API (free tier, no key required for light use)."""

from __future__ import annotations

from typing import Any

import httpx

from ..cache import RequestCache

S2_BASE = "https://api.semanticscholar.org/graph/v1"


class SemanticScholarClient:
    def __init__(self, cache: RequestCache | None = None, timeout: float = 30.0) -> None:
        self.cache = cache or RequestCache()
        self.timeout = timeout

    def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        url = f"{S2_BASE}{path}"
        cached = self.cache.get("GET", url, params)
        if cached is not None:
            cached["from_cache"] = True
            return cached

        headers = {"User-Agent": "IASA-NLP-Lab5-ResearchAgent/1.0"}
        with httpx.Client(timeout=self.timeout, follow_redirects=True) as client:
            resp = client.get(url, params=params, headers=headers)
            if resp.status_code == 404:
                body = {"found": False, "status": 404, "from_cache": False}
                self.cache.set("GET", url, params, body)
                return body
            resp.raise_for_status()
            data = resp.json()

        if isinstance(data, dict):
            data["from_cache"] = False
        body = data if isinstance(data, dict) else {"data": data, "from_cache": False}
        self.cache.set("GET", url, params, body)
        return body

    def paper(
        self,
        paper_id: str,
        fields: str | None = None,
    ) -> dict[str, Any]:
        default_fields = (
            "paperId,externalIds,title,abstract,year,authors,citationCount,"
            "referenceCount,url,publicationDate"
        )
        params = {"fields": fields or default_fields}
        return self._get(f"/paper/{paper_id}", params)

    def citations(
        self,
        paper_id: str,
        limit: int = 20,
        fields: str | None = None,
    ) -> dict[str, Any]:
        default_fields = "paperId,title,year,citationCount,externalIds"
        params = {
            "fields": fields or default_fields,
            "limit": min(max(limit, 1), 100),
        }
        return self._get(f"/paper/{paper_id}/citations", params)

    def references(
        self,
        paper_id: str,
        limit: int = 20,
        fields: str | None = None,
    ) -> dict[str, Any]:
        default_fields = "paperId,title,year,citationCount,externalIds"
        params = {
            "fields": fields or default_fields,
            "limit": min(max(limit, 1), 100),
        }
        return self._get(f"/paper/{paper_id}/references", params)

    def search(
        self,
        query: str,
        limit: int = 10,
        *,
        year: str | int | None = None,
        min_citation_count: int | None = None,
        sort_by: str = "citationCount",
        fields: str | None = None,
    ) -> dict[str, Any]:
        """
        Search papers by natural-language query (S2 relevance + optional filters).

        sort_by: 'citationCount' (client-side desc) or 'relevance' (API order).
        year: e.g. 2023 or '2020-2024' — passed to S2 `year` filter when set.
        """
        default_fields = (
            "paperId,externalIds,title,abstract,year,citationCount,"
            "referenceCount,url,publicationDate,venue"
        )
        fetch_limit = min(max(limit, 1), 100)
        # Request extra rows when sorting by citations so top-N is meaningful.
        api_limit = min(fetch_limit * 3, 100) if sort_by == "citationCount" else fetch_limit

        params: dict[str, Any] = {
            "query": query.strip(),
            "limit": api_limit,
            "fields": fields or default_fields,
        }
        if year is not None:
            params["year"] = str(year)
        if min_citation_count is not None and min_citation_count > 0:
            params["minCitationCount"] = str(min_citation_count)

        raw = self._get("/paper/search", params)
        papers = list(raw.get("data") or [])
        if sort_by == "citationCount":
            papers.sort(key=lambda p: int(p.get("citationCount") or 0), reverse=True)
        papers = papers[:fetch_limit]

        return {
            "query": query,
            "total": raw.get("total"),
            "offset": raw.get("offset", 0),
            "papers": papers,
            "count": len(papers),
            "sort_by": sort_by,
            "year_filter": str(year) if year is not None else None,
            "from_cache": raw.get("from_cache", False),
        }
