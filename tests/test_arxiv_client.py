"""Unit tests — arXiv client (offline + cached)."""

from __future__ import annotations

from research_mcp.research_server.clients.arxiv import (
    ArxivClient,
    _parse_feed,
    normalize_arxiv_id,
)
from tests.helpers import ATTENTION_PAPER, seed_arxiv_not_found

SAMPLE_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/1706.03762</id>
    <title>Attention Is All You Need</title>
    <summary>We propose the Transformer.</summary>
    <published>2017-06-12T00:00:00Z</published>
    <author><name>Author One</name></author>
  </entry>
</feed>"""


def test_normalize_arxiv_id():
    assert normalize_arxiv_id("arxiv:1706.03762") == "1706.03762"
    assert normalize_arxiv_id("https://arxiv.org/abs/1706.03762") == "1706.03762"


def test_parse_feed_extracts_fields():
    papers = _parse_feed(SAMPLE_FEED)
    assert len(papers) == 1
    assert papers[0]["arxiv_id"] == "1706.03762"
    assert "Attention" in papers[0]["title"]


def test_get_paper_from_cache(temp_cache):
    client = ArxivClient(temp_cache)
    r = client.get_paper("1706.03762")
    assert r["found"] is True
    assert r["from_cache"] is True
    assert r["paper"]["arxiv_id"] == "1706.03762"
    assert "Attention" in r["paper"]["title"]


def test_get_paper_unknown_not_in_cache(temp_cache):
    seed_arxiv_not_found(temp_cache, "9999.99999")
    client = ArxivClient(temp_cache)
    r = client.get_paper("9999.99999")
    assert r["found"] is False
