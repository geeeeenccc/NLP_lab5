# Lab 5 — Tool contracts (Block 1, Track A)

## Custom MCP server: `research-literature`

**Process:** separate stdio server — `py research_mcp/research_server/server.py`  
**Cache:** `.cache/research_mcp/` keyed by `(HTTP method, URL, query params)` — not by eval task id.

| Tool | Purpose | Side effects |
|------|---------|--------------|
| `arxiv_search` | Search arXiv Atom API | Cache write on miss |
| `arxiv_get_paper` | Metadata for one arXiv id | Cache write on miss |
| `semantic_scholar_search` | Topic search + citation/year filters; client sort by `citationCount` | Cache write on miss |
| `semantic_scholar_paper` | Paper node from S2 Graph API | Cache write on miss |
| `semantic_scholar_citations` | Incoming citations (who cites this paper) | Cache write on miss |
| `semantic_scholar_references` | Bibliography / references (what this paper cites) | Cache write on miss |
| `validate_citation_ids` | Check ids exist (arxiv/S2) | Read-only (+ cache via lookups) |
| `research_note_save` | Agent scratchpad notes | Writes `.data/research_notes/` |
| `research_note_list` | List notes | Read-only |
| `cache_stats` | Cache diagnostics | Read-only |

### Error handling (retriable vs not)

| Error | Retriable? |
|-------|------------|
| Network timeout, HTTP 429/5xx | Yes |
| Invalid arXiv query syntax | No |
| Unknown paper id (404) | No — return `valid: false` |
| Empty citation id | No |

## Third-party MCP (required)

Use **`@modelcontextprotocol/server-fetch`** (or community `mcp-server-fetch`) for generic HTTP GET — useful for OpenAlex / PDF links not wrapped yet.

Example Cursor config: `config/mcp_servers.example.json`.

## Block 2 (teammate): LangGraph agent

Your agent must:

- Discover tools from MCP at startup (not hardcoded list at import time)
- StateGraph + conditional edge + checkpointer + human interrupt
- Call **both** MCP servers (custom + third-party)

Block 1 delivers only the servers; Block 2 wires LangGraph + eval harness.
