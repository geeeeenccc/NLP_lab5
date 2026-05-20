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

## Batch eval (`eval/run_eval.py`)

```powershell
# List tasks by category
py eval/run_eval.py --list

# Run + rule-based grade one task
py eval/run_eval.py --run lit-001 --no-fetch

# Run all 30 tasks (long on CPU — consider --pause 8 for S2 rate limits)
py eval/run_eval.py --run-all --no-fetch --pause 8

# Re-grade from existing agent logs without re-running
py eval/run_eval.py --evaluate-only --run lit-001
```

Outputs:
- Agent log: `logs/log_{model}_{task_id}.json`
- Eval result: `eval/results/eval_{model}_{task_id}.json`
- Batch summary: `eval/results/eval_{model}_summary.json`

## Quick manual test (one task)

```powershell
py -m agent --no-fetch --task-id lit-001 --thread-id eval-lit-001 "What is arXiv paper 1706.03762 about?"
```

After the run:
- Summary trajectory: `.data/trajectories/eval-lit-001.jsonl`
- Full structured log: `logs/log_{model}_lit-001.json` (JSONL, one event per line)

Resume after HITL (same task id / thread):

```powershell
py -m agent --resume --task-id lit-001 --thread-id eval-lit-001
```
