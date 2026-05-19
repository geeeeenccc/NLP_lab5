"""arXiv API client (Atom feed) with request-level caching."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Any
from urllib.parse import urlencode

import time

import httpx

from ..cache import RequestCache

ARXIV_USER_AGENT = "IASA-NLP-Lab5-ResearchAgent/1.0 (contact: student@example.edu)"

ARXIV_API = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def normalize_arxiv_id(raw: str) -> str:
    raw = raw.strip()
    raw = re.sub(r"^https?://arxiv\.org/abs/", "", raw, flags=re.I)
    raw = raw.replace("arxiv:", "").strip()
    return raw


def _parse_feed(xml_text: str) -> list[dict[str, Any]]:
    root = ET.fromstring(xml_text)
    papers: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", ATOM_NS):
        arxiv_id = ""
        id_el = entry.find("atom:id", ATOM_NS)
        if id_el is not None and id_el.text:
            arxiv_id = id_el.text.rstrip("/").split("/")[-1]
        title_el = entry.find("atom:title", ATOM_NS)
        summary_el = entry.find("atom:summary", ATOM_NS)
        published_el = entry.find("atom:published", ATOM_NS)
        authors = [
            a.find("atom:name", ATOM_NS).text.strip()
            for a in entry.findall("atom:author", ATOM_NS)
            if a.find("atom:name", ATOM_NS) is not None and a.find("atom:name", ATOM_NS).text
        ]
        doi = None
        for link in entry.findall("atom:link", ATOM_NS):
            if link.attrib.get("title") == "doi":
                doi = link.attrib.get("href")
        papers.append(
            {
                "arxiv_id": arxiv_id,
                "title": (title_el.text or "").strip().replace("\n", " ") if title_el is not None else "",
                "abstract": (summary_el.text or "").strip().replace("\n", " ") if summary_el is not None else "",
                "published": (published_el.text or "")[:10] if published_el is not None else "",
                "authors": authors,
                "doi": doi,
                "url": f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else None,
            }
        )
    return papers


class ArxivClient:
    def __init__(self, cache: RequestCache | None = None, timeout: float = 30.0) -> None:
        self.cache = cache or RequestCache()
        self.timeout = timeout

    def search(
        self,
        query: str,
        max_results: int = 10,
        start: int = 0,
        sort_by: str = "relevance",
    ) -> dict[str, Any]:
        sort_map = {
            "relevance": "relevance",
            "lastUpdatedDate": "lastUpdatedDate",
            "submittedDate": "submittedDate",
        }
        params = {
            "search_query": query,
            "start": start,
            "max_results": min(max(max_results, 1), 50),
            "sortBy": sort_map.get(sort_by, "relevance"),
            "sortOrder": "descending",
        }
        url = f"{ARXIV_API}?{urlencode(params)}"
        cached = self.cache.get("GET", url, None)
        if cached is not None:
            cached["from_cache"] = True
            return cached

        headers = {"User-Agent": ARXIV_USER_AGENT}
        papers: list[dict[str, Any]] | None = None
        last_err: Exception | None = None
        for attempt in range(5):
            try:
                time.sleep(3.0)  # arXiv fair-use: ~1 request / 3s
                with httpx.Client(timeout=self.timeout, follow_redirects=True) as client:
                    resp = client.get(url, headers=headers)
                    if resp.status_code == 429:
                        last_err = httpx.HTTPStatusError(
                            "429 Too Many Requests", request=resp.request, response=resp
                        )
                        time.sleep(5.0 * (attempt + 1))
                        continue
                    resp.raise_for_status()
                    papers = _parse_feed(resp.text)
                    break
            except httpx.HTTPError as e:
                last_err = e
                time.sleep(2.0 * (attempt + 1))
        if papers is None:
            raise last_err or RuntimeError("arxiv_search failed after retries")

        body = {"query": query, "count": len(papers), "papers": papers, "from_cache": False}
        self.cache.set("GET", url, None, body)
        return body

    def get_paper(self, arxiv_id: str) -> dict[str, Any]:
        aid = normalize_arxiv_id(arxiv_id)
        result = self.search(query=f"id:{aid}", max_results=1)
        papers = result.get("papers", [])
        if not papers:
            return {"found": False, "arxiv_id": aid, "paper": None}
        return {"found": True, "arxiv_id": aid, "paper": papers[0], "from_cache": result.get("from_cache", False)}
