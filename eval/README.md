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
  "expected_topics": ["optional", "keywords"],
  "requires_citations": true,
  "notes": "optional hint for grading"
}
```

## Quick manual test (one task)

```powershell
py -m agent --no-fetch --thread-id eval-lit-001 "What is arXiv paper 1706.03762 about?"
```

Check `.data/trajectories/eval-lit-001.jsonl` after the run.
