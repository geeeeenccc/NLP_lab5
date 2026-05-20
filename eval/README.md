# Eval harness (Block 2)

**Teammate:** implement batch runner and fill `tasks.json` (≥30 items).

## Files

| File | Status |
|------|--------|
| `tasks.example.json` | Example format (2 tasks) |
| `tasks.json` | **You create** — full eval set |
| `run_eval.py` | **You create** — batch runner |
| `results.json` | Generated after run |

See [`../docs/FOR_TEAMMATE.md`](../docs/FOR_TEAMMATE.md) for full instructions (UA).

## Task JSON schema

```json
{
  "id": "lit-001",
  "question": "Free-form natural language question",
  "expected_tools": {
    "must_include": ["arxiv_get_paper", "semantic_scholar_references"],
    "must_not_include": [],
    "policy": "must_include"
  },
  "min_tool_calls": 2,
  "max_tool_calls": 6,
  "notes": "optional hint for grading"
}
```

`expected_tools.must_include` uses MCP tool names from `research_mcp` and optional `fetch` (see `docs/TOOL_CONTRACTS.md`).

## Quick manual test (one task)

```powershell
py -m agent --no-fetch --thread-id eval-lit-001 "What is arXiv paper 1706.03762 about?"
```

Check `.data/trajectories/eval-lit-001.jsonl` after the run.
