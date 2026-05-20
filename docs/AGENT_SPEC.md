# Agent Design & Specification — Track A (Literature Research)

## Backbone: [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)

| Setting | Value |
|---------|--------|
| Model | `Qwen/Qwen3.5-4B` |
| Mode | Instruct / tool-calling (`enable_thinking: false`) |
| Serving | OpenAI-compatible API (vLLM recommended) |
| Env | Optional: `OPENAI_BASE_URL` (vLLM). Default: Ollama `qwen3.5:4b` @ `:11434` |

```powershell
# Recommended (GPU server)
vllm serve Qwen/Qwen3.5-4B --port 8000 --max-model-len 32768 --language-model-only
$env:OPENAI_BASE_URL = "http://localhost:8000/v1"
$env:LAB5_MODEL_ID = "Qwen/Qwen3.5-4B"
```

## Control flow (LangGraph)

```mermaid
flowchart TD
    START([START]) --> plan[plan]
    plan --> research[research]
    research -->|tool_calls| tools[tools / MCP]
    research -->|no tool_calls| validate[validate]
    tools --> extract[extract_facts]
    extract --> research
    validate -->|invalid citations + budget| research
    validate -->|invalid + no budget| human[human_review]
    validate -->|ok| answer[prepare_answer]
    human -->|interrupt resume| answer
    answer --> END([END])
```

## State schema (`AgentState`)

| Field | Role |
|-------|------|
| `messages` | Transient LLM + tool scratchpad (`add_messages`) |
| `research_question` | User task |
| `plan` | Numbered research plan from planner node |
| `facts` | Durable paper snippets (`operator.add`) |
| `validated_ids` | IDs confirmed via `validate_citation_ids` |
| `citation_validation` | Candidate vs validated sets |
| `tool_calls_count` | Budget counter (max 20) |
| `phase` | `plan` → `research` → `validate` → `done` |
| `final_answer` | Grounded synthesis |
| `awaiting_human` | Set at `human_review` interrupt |

## MCP integration

| Server | Type | Tools |
|--------|------|-------|
| `research` | Custom (stdio) | `arxiv_search`, `arxiv_get_paper`, `semantic_scholar_search`, `semantic_scholar_*`, `validate_citation_ids`, `research_note_*`, `cache_stats` |
| `fetch` | Third-party (`mcp-server-fetch`, `py -m mcp_server_fetch`) | HTTP fetch for publisher pages |

Tools are **discovered at startup** via `langchain-mcp-adapters` — not hardcoded in the graph.

## Policies

1. **No hallucinated IDs** — planner + system prompt forbid inventing arXiv/DOI.
2. **Tool budget** — `MAX_TOOL_CALLS=20`, `MAX_GRAPH_STEPS=30`.
3. **Citation validation** — `validate_citation_ids` before final answer; if still invalid → `human_review` interrupt.
4. **Persistence** — SQLite checkpointer at `.data/checkpoints.sqlite`.
5. **Human-in-the-loop** — `interrupt_before=["human_review"]`; resume with `py -m agent --resume --thread-id <id>`.

## CLI

```powershell
cd NLP_lab5
pip install -r requirements-lab5.txt -r requirements-agent.txt
ollama pull qwen3.5:4b

py -m agent --list-tools
py -m agent --no-fetch "What are recent advances in retrieval-augmented generation for scientific QA?"
py -m agent -i --no-fetch
py -m agent --no-fetch "Find 5 most cited papers on encoder-decoder from 2023"

# Checkpoint / interrupt
py -m agent --status --thread-id cli-run-1
py -m agent --resume --thread-id cli-run-1

# Research-only MCP (no fetch)
py -m agent --no-fetch "..."
```

Trajectories are logged to `.data/trajectories/<thread_id>.jsonl` via `agent/trajectory.py`.

Structured run logs (JSONL events in `logs/log_{model}_{task_id}.json`) via `agent/run_logger.py`:
per-node, LLM calls, tool calls, routing, budgets, HITL, and derived eval metrics.
Pass `--task-id lit-001` on the CLI for eval runs; omit for auto-numbered `logs/log_{model}_0001.json`.
Set `LAB5_DISABLE_LOG=1` to disable (tests use this by default).

## Files

| Module | Responsibility |
|--------|----------------|
| `agent/config.py` | Model, limits, MCP paths |
| `agent/llm.py` | Qwen3.5-4B factory |
| `agent/mcp_tools.py` | Multi-server MCP client |
| `agent/state.py` | TypedDict state |
| `agent/nodes.py` | Graph nodes + routers |
| `agent/graph.py` | `StateGraph` compile + checkpointer |
| `agent/__main__.py` | CLI entry |
