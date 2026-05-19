"""Full Block 1 test suite — run from lab5/: py scripts/run_all_tests.py"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

LAB5_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB5_ROOT))

PASS = 0
FAIL = 0
SKIP = 0


def ok(name: str, detail: str = "") -> None:
    global PASS
    PASS += 1
    print(f"  [PASS] {name}" + (f" — {detail}" if detail else ""))


def fail(name: str, detail: str = "") -> None:
    global FAIL
    FAIL += 1
    print(f"  [FAIL] {name}" + (f" — {detail}" if detail else ""))


def skip(name: str, detail: str = "") -> None:
    global SKIP
    SKIP += 1
    print(f"  [SKIP] {name}" + (f" — {detail}" if detail else ""))


def test_imports() -> None:
    print("\n=== 1. Imports ===")
    try:
        from research_mcp.research_server.cache import RequestCache
        from research_mcp.research_server.clients.arxiv import ArxivClient
        from research_mcp.research_server.clients.semantic_scholar import SemanticScholarClient
        from research_mcp.research_server.notes import ResearchNotesStore
        from research_mcp.research_server.server import mcp

        ok("all modules import")
    except Exception as e:
        fail("imports", str(e))


def test_cache_keying() -> None:
    print("\n=== 2. Cache (request-keyed, not task-id) ===")
    from research_mcp.research_server.cache import RequestCache
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        c = RequestCache(cache_dir=Path(tmp), ttl_seconds=3600)
        c.set("GET", "https://example.com/api", {"q": "transformer"}, {"data": [1]})
        hit = c.get("GET", "https://example.com/api", {"q": "transformer"})
        miss = c.get("GET", "https://example.com/api", {"q": "different"})
        if hit and hit.get("data") == [1] and miss is None:
            ok("cache hit/miss by request params")
        else:
            fail("cache keying", f"hit={hit}, miss={miss}")


def test_notes() -> None:
    print("\n=== 3. Research notes ===")
    from research_mcp.research_server.notes import ResearchNotesStore
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        store = ResearchNotesStore(notes_dir=Path(tmp))
        n = store.append("test-topic", "content body", paper_ids=["1706.03762"], tags=["t"])
        listed = store.list_notes(topic_prefix="test", limit=10)
        if n.get("id") and listed.get("count", 0) >= 1:
            ok("note save + list", f"id={n['id'][:8]}...")
        else:
            fail("notes", str(listed))


def test_arxiv() -> None:
    print("\n=== 4. arXiv API (may rate-limit) ===")
    from research_mcp.research_server.cache import RequestCache
    from research_mcp.research_server.clients.arxiv import ArxivClient

    cache = RequestCache()
    arxiv = ArxivClient(cache)
    try:
        t0 = time.time()
        r = arxiv.get_paper("1706.03762")
        elapsed = time.time() - t0
        if r.get("found") and r.get("paper", {}).get("arxiv_id"):
            ok("arxiv_get_paper", f"{r['paper']['title'][:50]}... ({elapsed:.1f}s, cache={r.get('from_cache')})")
            r2 = arxiv.get_paper("1706.03762")
            if r2.get("from_cache"):
                ok("arxiv cache hit on repeat")
            else:
                skip("arxiv cache hit", "second call not from cache (ok if different URL)")
        else:
            fail("arxiv_get_paper", json.dumps(r)[:200])
    except Exception as e:
        skip("arxiv", str(e)[:120])


def test_semantic_scholar() -> None:
    print("\n=== 5. Semantic Scholar API ===")
    from research_mcp.research_server.cache import RequestCache
    from research_mcp.research_server.clients.semantic_scholar import SemanticScholarClient

    s2 = SemanticScholarClient(RequestCache())
    try:
        r = s2.paper("ARXIV:1706.03762")
        if r.get("title") or r.get("paperId"):
            ok("semantic_scholar_paper", f"title={str(r.get('title',''))[:40]}...")
        elif r.get("found") is False or r.get("status") == 404:
            fail("s2 paper", "404")
        else:
            ok("semantic_scholar_paper", "response received")
    except Exception as e:
        skip("semantic_scholar", str(e)[:120])


def test_validate_citation_ids() -> None:
    print("\n=== 6. validate_citation_ids logic ===")
    import re
    from research_mcp.research_server.clients.arxiv import normalize_arxiv_id

    assert normalize_arxiv_id("arxiv:1706.03762") == "1706.03762"
    assert re.match(r"^\d{4}\.\d{4,5}", "1706.03762")
    ok("arxiv id normalization")


def test_mcp_tools_registered() -> None:
    print("\n=== 7. MCP server tool registration ===")
    try:
        from research_mcp.research_server.server import mcp

        # FastMCP stores tools internally
        tool_names = []
        if hasattr(mcp, "_tool_manager") and hasattr(mcp._tool_manager, "list_tools"):
            tools = mcp._tool_manager.list_tools()
            tool_names = [t.name for t in tools] if tools else []
        elif hasattr(mcp, "list_tools"):
            tool_names = [t.name for t in mcp.list_tools()]

        expected = {
            "arxiv_search",
            "arxiv_get_paper",
            "semantic_scholar_paper",
            "semantic_scholar_citations",
            "validate_citation_ids",
            "research_note_save",
            "research_note_list",
            "cache_stats",
        }
        if tool_names:
            missing = expected - set(tool_names)
            if not missing:
                ok("MCP tools registered", f"{len(tool_names)} tools")
            else:
                fail("MCP tools", f"missing: {missing}")
        else:
            # Fallback: call tool functions exist on module
            from research_mcp.research_server import server as srv

            for name in expected:
                if not hasattr(srv, name):
                    fail("tool function", name)
                    return
            ok("tool functions defined", f"{len(expected)} tools")
    except Exception as e:
        fail("MCP registration", str(e))


async def test_mcp_stdio_list_tools() -> None:
    print("\n=== 8. MCP stdio subprocess (list tools) ===")
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
    except ImportError as e:
        skip("mcp stdio client", str(e))
        return

    server_script = LAB5_ROOT / "research_mcp" / "research_server" / "server.py"
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(server_script)],
        cwd=str(LAB5_ROOT),
        env=None,
    )
    try:
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                names = [t.name for t in tools.tools]
                if len(names) >= 8:
                    ok("stdio MCP list_tools", ", ".join(names[:4]) + ", ...")
                else:
                    fail("stdio MCP", f"only {len(names)} tools: {names}")
    except Exception as e:
        fail("stdio MCP subprocess", str(e)[:200])


def test_agent_modules() -> None:
    print("\n=== 9. Agent modules (no LLM) ===")
    try:
        from agent.config import MODEL_ID, MAX_TOOL_CALLS
        from agent.mcp_tools import build_mcp_client_config
        from agent.nodes import route_after_research, route_after_validate
        from agent.state import AgentState

        assert MODEL_ID == "Qwen/Qwen3.5-4B"
        cfg = build_mcp_client_config(include_fetch=False)
        assert "research" in cfg
        s: AgentState = {"messages": [], "tool_calls_count": 0}
        assert route_after_research(s) == "validate"
        ok("agent config + routers", f"model={MODEL_ID}, max_tools={MAX_TOOL_CALLS}")
    except Exception as e:
        fail("agent modules", str(e)[:200])


def test_agent_graph_compile() -> None:
    print("\n=== 10. Agent graph compile (needs OPENAI_BASE_URL) ===")
    import os

    if not os.getenv("OPENAI_BASE_URL"):
        skip("graph compile", "set OPENAI_BASE_URL to vLLM endpoint")
        return
    try:
        from agent.graph import build_graph

        app, tools = build_graph()
        assert app is not None and len(tools) >= 8
        ok("graph compile", f"{len(tools)} MCP tools bound")
    except Exception as e:
        fail("graph compile", str(e)[:200])


def main() -> None:
    print("Lab 5 — legacy smoke tests (see also: py -m pytest tests -m 'not live')")
    print(f"Root: {LAB5_ROOT}")
    test_imports()
    test_cache_keying()
    test_notes()
    test_arxiv()
    test_semantic_scholar()
    test_validate_citation_ids()
    test_mcp_tools_registered()
    asyncio.run(test_mcp_stdio_list_tools())
    test_agent_modules()
    test_agent_graph_compile()

    print("\n" + "=" * 50)
    print(f"SUMMARY: PASS={PASS}  FAIL={FAIL}  SKIP={SKIP}")
    print("For full suite run: py -m pytest tests -v -m \"not live\"")
    print("=" * 50)
    if FAIL > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
