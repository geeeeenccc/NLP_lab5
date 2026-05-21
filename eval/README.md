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
# Uses LAB5_MODEL_ID from env/.env to pick logs/log_{model}_{task_id}.json
# Updates eval/results/eval_{model}_{task_id}.json and merges into eval_{model}_summary.json
py eval/run_eval.py --evaluate-only --run lit-001
py eval/run_eval.py --evaluate-only --run-all

# Re-grade a specific model's logs (overrides LAB5_MODEL_ID)
py eval/run_eval.py --evaluate-only --run-all --model meta-llama/llama-3.1-8b-instruct

# Print results table from a saved batch summary (no agent run)
py eval/run_eval.py --summary eval/results/eval_qwen3.5_4b_summary.json
```

Hybrid / `llm_judge` tasks call `eval/llm_judge.py` (same `OPENAI_BASE_URL` / `OPENAI_API_KEY`, model from `LAB5_MODEL_JUDGE_ID`):

```env
LAB5_MODEL_JUDGE_ID=google/gemini-2.5-flash-001
LAB5_JUDGE_TEMPERATURE=0.2
```

After `--run` / `--run-all`, the summary table is printed automatically. Columns:

| Column | Meaning |
|--------|---------|
| `score` | 0–3 (LLM judge for hybrid/llm_judge tasks; rules-only otherwise) |
| `pass` | `Y` / `N` overall pass |
| check columns (`answer`, `grounded`, `judge`, …) | `Y` met, `N` failed, `-` skipped, `.` N/A |
| `time` | Agent run wall time from log (`run_end.wall_clock_s`) |
| `tokens` | Sum of `llm_call.total_tokens` in agent log (agent only, not judge) |
| `tools` | unique tools used / expected `must_include` count |
| `calls` | tool calls used / `min-max` allowed range |
| `forbid` | forbidden-behavior violations or `none` |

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
