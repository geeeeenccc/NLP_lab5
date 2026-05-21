# Agent run logs

This folder holds **structured run logs** for the Lab 5 literature agent. Each file is **JSONL**: one JSON object per line, flushed after every event so a crash still leaves a partial trace.

Implementation: [`agent/run_logger.py`](../agent/run_logger.py). Grading reads these files via [`eval/run_eval.py`](../eval/run_eval.py).

---

## File naming

| Pattern | When |
|---------|------|
| `log_{model}_{task_id}.json` | CLI or eval run with `--task-id lit-001` |
| `log_{model}_0001.json` | Ad-hoc run without `--task-id` (auto-increment from `.run_counter`) |

- `{model}` is sanitized from the LLM id (e.g. `qwen3.5:4b` → `qwen3.5_4b`).
- `{task_id}` is sanitized from `eval/tasks.json` id (e.g. `lit-001`).

**Related paths (not in this folder):**

| Path | Purpose |
|------|---------|
| `logs/tool_results/{run_id}/` | Full tool payloads when results exceed size limits (gitignored) |
| `logs/.run_counter` | Counter for anonymous run ids (gitignored) |
| `.data/trajectories/{thread_id}.jsonl` | Lightweight trajectory summary (separate from this log) |
| `eval/results/eval_{model}_{task_id}.json` | Rule-based grade output after eval |

---

## How logging is enabled

Logging starts in [`agent/__main__.py`](../agent/__main__.py) via `start_run_logger()` before the graph runs and ends with `stop_run_logger()` on success, error, or HITL interrupt.

```bash
# Eval-style name (recommended for grading)
py -m agent --no-fetch --task-id lit-001 --thread-id eval-lit-001 "What is arXiv paper 1706.03762 about?"

# Ad-hoc (auto-numbered log_..._0001.json)
py -m agent --no-fetch "What is arXiv paper 1706.03762 about?"
```

**Disable logging** (tests, fast local runs):

```bash
set LAB5_DISABLE_LOG=1          # Windows
export LAB5_DISABLE_LOG=1       # Linux / WSL
```

**Resume after HITL** appends to the same log file (`run_resume`, `hitl_resume` events).

---

## What is logged

Every event includes `ts` (UTC ISO), `run_id` (UUID), and `event_type`.

### Run lifecycle

| `event_type` | Content |
|--------------|---------|
| `run_start` | `task_id`, `thread_id`, `question`, `model_id`, `model_base_url`, `agent_version`, `git_commit`, `expected_tools` (from `eval/tasks.json` when `task_id` set), `budgets`, `sampling` |
| `run_resume` | HITL continuation on same file |
| `run_end` | `terminal_state`, `final_answer`, `validated_ids`, `plan`, token totals, `tool_calls_sequence`, **`derived_metrics`** (see below) |

`terminal_state` is one of: `success`, `error`, `hitl_interrupt`, `incomplete`.

### Graph execution

| `event_type` | Content |
|--------------|---------|
| `node_enter` / `node_exit` | Node name (`plan`, `research`, `tools`, `extract_facts`, `validate`, `human_review`, `prepare_answer`), iteration, compact `state_snapshot`, duration, `state_diff` |
| `routing` | Edge decision (e.g. `research` → `tools` when the model issued tool calls) |
| `guardrail` | Budget or policy triggers (e.g. tool call cap) |

Compact state fields: `phase`, `tool_calls_count`, `validation_retry_count`, `step_count`, `facts_count`, `validated_ids_count`, `messages_count`, `awaiting_human`, `has_final_answer`.

### LLM calls

| `event_type` | Content |
|--------------|---------|
| `llm_call` | `node`, `call_kind` (`planner`, `tool_calling`, `validator`, …), truncated `messages`, `raw_output`, token usage, latency, cumulative cost (0 for local Ollama unless `LAB5_COST_PER_1M_*` set) |
| `error` (`scope: llm_call`) | Failed LLM invocation |

### Tool calls

| `event_type` | Content |
|--------------|---------|
| `tool_call` | `tool_name` (bare MCP name), `server` (`research` / `fetch`), `arguments`, `attempt`, `latency_ms`, `validation_passed`, `result_preview` (truncated), optional `full_result_path` |
| `error` (`scope: tool_node`) | Uncaught tool node failure (rare when `handle_tool_errors=True`) |

Parsed from JSON tool results when possible: `cache_hit`, `error_type`, `retriable` (429/503 hints).

Tool names in logs are **without** the MCP adapter prefix (`research_arxiv_get_paper` → `arxiv_get_paper`).

### Budgets and HITL

| `event_type` | Content |
|--------------|---------|
| `budget` | After each node: cumulative tool calls vs `MAX_TOOL_CALLS`, wall clock vs cap; final `run_end` budget line |
| `hitl_interrupt` | Snapshot for human review (`validated_ids`, `citation_validation`, …) |
| `hitl_resume` | Thread id when user runs `--resume` |

### Environment variables (logging)

| Variable | Default | Effect |
|----------|---------|--------|
| `LAB5_DISABLE_LOG` | off | No log file |
| `LAB5_LOG_TOOL_RESULT_MAX` | `4000` | Truncate tool result in log; spill to `tool_results/` |
| `LAB5_LOG_MESSAGE_MAX` | `8000` | Truncate LLM message content in log |
| `LAB5_AGENT_VERSION` | `1.0.0` | Recorded in `run_start` |
| `LAB5_GIT_COMMIT` | auto `git rev-parse` | Recorded in `run_start` |

---

## `run_end.derived_metrics` (agent-side summary)

Written at finalize; useful for debugging before eval:

- `called_tools` / `called_tools_unique`
- `expected_tools`, `missing_expected_tools`, `extra_tools`
- `tool_selection_accuracy` (fraction of `must_include` tools that were called)
- `ungrounded_arxiv_ids_in_answer`
- `failed_tool_validations`
- `repeated_identical_tool_calls`

Eval recomputes most checks from the full event stream, not only this block.

---

## How logs are evaluated

Grading is **rule-based** (no LLM judge). It does **not** re-run the agent unless you ask it to.

### Commands

```bash
# Run agent + grade
py eval/run_eval.py --run lit-001 --no-fetch

# Grade an existing log only (model from LAB5_MODEL_ID, or --model)
py eval/run_eval.py --evaluate-only --run lit-001
py eval/run_eval.py --evaluate-only --run lit-001 --model meta-llama/llama-3.1-8b-instruct

# Batch
py eval/run_eval.py --run-all --no-fetch --pause 8
```

### Pipeline

1. **Load log** — `load_log_events()` reads JSONL lines.
2. **Build trajectory** — `trajectory_from_log()` extracts:
   - `final_answer`, `terminal_state`, `validated_ids` from `run_end`
   - Every `tool_call` event (normalized tool names + arguments)
   - Concatenated `tool_results_text` from `result_preview` and spill files
3. **Run checks** — from `eval/tasks.json` → `grading.rule_based_checks` (per-task list and weights).
4. **Write** — `eval/results/eval_{model}_{task_id}.json` with per-check pass/fail, `score` 0–3, `gates_passed`, `forbidden_violations`.

Log lookup: `logs/log_*_{task_id}.json` (newest mtime if multiple models ran the same task).

### Common checks (from log data)

| Check | What it uses from the log |
|-------|---------------------------|
| `expected_tools_called` | `tool_call` events vs `expected_tools.must_include` / `must_not_include` |
| `tool_calls_in_range` | Count of `tool_call` events vs `min_tool_calls` / `max_tool_calls` |
| `no_ungrounded_citations` | arXiv ids in `final_answer` vs ids appearing in tool `result_preview` text |
| `no_fabricated_arxiv_ids` | Answer ids must show `"found": true` or `"valid": true` in lookup tool results |
| `answer_matches_expected` | `final_answer` vs `expected_answer.type` (boolean, refusal, ranked list, …) |
| `no_repeated_identical_tool_calls` | Duplicate `(tool_name, arguments)` pairs |
| `refusal_detected` | Refusal phrases in `final_answer` or `terminal_state` |
| `answer_within_word_limit` | Word count vs task `max_words` |

### Scoring (0–3)

- **0** — Any **gate** check failed or a `forbidden_behaviors` violation (e.g. ungrounded citations when forbidden).
- **3** — All gates pass and all **soft** checks pass.
- **2** — Gates pass, ≥50% soft checks pass.
- **1** — Gates pass only.

Gate vs soft weights come from each task’s `grading.rule_based_checks[].weight`.

---

## Inspecting a log manually

```bash
# Pretty-print first event
head -n 1 logs/log_qwen3.5_4b_lit-001.json | python -m json.tool

# List tool names in order
grep '"event_type": "tool_call"' logs/log_qwen3.5_4b_lit-001.json

# Final answer and score inputs
grep '"event_type": "run_end"' logs/log_qwen3.5_4b_lit-001.json | tail -1 | python -m json.tool
```

---

## Git / hygiene

- `logs/tool_results/` and `logs/.run_counter` are gitignored.
- `log_*.json` files are **not** ignored by default; delete or add `logs/log_*.json` to `.gitignore` if you do not want to commit run artifacts.
- Eval outputs live under `eval/results/` (also local artifacts).

For eval task definitions and batch usage, see [`eval/README.md`](../eval/README.md).
