import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research_mcp.research_server.clients.arxiv import ArxivClient, _parse_feed
from research_mcp.research_server.cache import RequestCache

SAMPLE = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/1706.03762</id>
    <title>Attention Is All You Need</title>
    <summary>We propose the Transformer.</summary>
    <published>2017-06-12T00:00:00Z</published>
    <author><name>Author One</name></author>
  </entry>
</feed>"""

papers = _parse_feed(SAMPLE)
assert papers[0]["arxiv_id"] == "1706.03762"
print("arxiv parser OK:", papers[0]["title"])

cache = RequestCache()
url = (
    "https://export.arxiv.org/api/query?"
    "search_query=id%3A1706.03762&start=0&max_results=1&sortBy=relevance&sortOrder=descending"
)
cache.set("GET", url, None, {"query": "id:1706.03762", "count": 1, "papers": papers, "from_cache": False})
r = ArxivClient(cache).get_paper("1706.03762")
assert r["found"] and r["from_cache"]
print("arxiv cache path OK:", r["paper"]["arxiv_id"])
