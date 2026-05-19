# IASA NLP — Lab 5 (Track A: Literature Research Agent)

Scientific literature agent: **MCP tools** (arXiv + Semantic Scholar) + **LangGraph** + **Qwen3.5-4B** (Ollama by default).

| Block | Owner | Content |
|-------|--------|---------|
| 1 | You (MCP + agent) | This repo |
| 2 | Teammate | Eval ≥30 tasks, ablations, report → see [`docs/FOR_TEAMMATE.md`](docs/FOR_TEAMMATE.md) |

---

## Quick start (first time)

**Requirements:** Python 3.10+, [Ollama](https://ollama.com/download/windows)

```powershell
git clone https://github.com/geeeeenccc/NLP_lab5.git
cd NLP_lab5

py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-lab5.txt -r requirements-agent.txt

ollama pull qwen3.5:4b
```

Check MCP tools (no LLM):

```powershell
py -m agent --list-tools
```

Run the agent (Ollama must be running in the tray):

```powershell
py -m agent --no-fetch "What is arXiv paper 1706.03762 about?"
```

Interactive chat (free-form questions, no task menu):

```powershell
py -m agent -i --no-fetch
```

---

## Example questions & what to expect

| Question | Expected behavior | Typical time* |
|----------|-------------------|---------------|
| `What is arXiv paper 1706.03762 about?` | Summary of **Attention Is All You Need**, validated `[arxiv:1706.03762]` | ~3–7 min |
| `Find 5 most cited papers on encoder-decoder from 2023` | Uses **`semantic_scholar_search`** (citations + year); needs S2 API (may 429 without key) | ~5–10 min |
| Ukrainian free-form, e.g. «знайди 5 найцитованіших…» | Same as above; agent infers intent | varies |

\*Ollama on CPU is slow: several LLM calls per run (plan → research/tools → answer).

**Demo tip:** use the single-paper query for a reliable live demo.

---

## Common commands

```powershell
# List MCP tools
py -m agent --list-tools

# One-shot question
py -m agent --no-fetch "Your question here"

# Chat loop
py -m agent -i --no-fetch

# Debug routing
py -m agent --no-fetch --debug "…"

# Checkpoint / human-review resume
py -m agent --status --thread-id cli-run-1
py -m agent --resume --thread-id cli-run-1
```

Optional env (only if you need vLLM instead of Ollama):

```powershell
$env:OPENAI_BASE_URL = "http://localhost:8000/v1"
$env:LAB5_MODEL_ID = "Qwen/Qwen3.5-4B"
$env:LAB5_USE_OLLAMA = "0"
```

Optional: Semantic Scholar API key (fewer 429 errors) — set `S2_API_KEY` when supported in client.

---

## Tests

```powershell
pip install -r requirements-dev.txt
py -m pytest tests -v -m "not live"
```

---

## Project layout

```
agent/              # LangGraph + CLI
research_mcp/       # Custom MCP server (stdio)
config/             # MCP JSON for Cursor
docs/               # AGENT_SPEC, TOOL_CONTRACTS, FOR_TEAMMATE
eval/               # tasks.json template for Block 2
scripts/            # helpers
tests/
```

---

## Docs

- [`docs/AGENT_SPEC.md`](docs/AGENT_SPEC.md) — graph, state, policies  
- [`docs/TOOL_CONTRACTS.md`](docs/TOOL_CONTRACTS.md) — MCP tools  
- [`docs/FOR_TEAMMATE.md`](docs/FOR_TEAMMATE.md) — eval + report guide (Ukrainian)
