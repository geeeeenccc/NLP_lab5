"""Lab 5 agent configuration — Qwen3.5-4B backbone + budgets."""

from __future__ import annotations

import os
from pathlib import Path

LAB5_ROOT = Path(__file__).resolve().parents[1]

# --- LLM (Qwen3.5-4B) ---
# Default backend: Ollama (no env vars needed). Override with OPENAI_BASE_URL for vLLM.
#   ollama pull qwen3.5:4b
OLLAMA_BASE_URL = "http://localhost:11434/v1"
OLLAMA_DEFAULT_MODEL = "qwen3.5:4b"
MODEL_ID = os.getenv("LAB5_MODEL_ID", OLLAMA_DEFAULT_MODEL)
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "EMPTY")

# Instruct mode for tool-calling (disable thinking blocks in API responses)
LLM_EXTRA_BODY = {
    "chat_template_kwargs": {"enable_thinking": False},
}
LLM_TEMPERATURE = float(os.getenv("LAB5_TEMPERATURE", "0.7"))
LLM_TOP_P = float(os.getenv("LAB5_TOP_P", "0.8"))
LLM_MAX_TOKENS = int(os.getenv("LAB5_MAX_TOKENS", "4096"))

# --- Run limits (assignment: cap cost/latency) ---
MAX_TOOL_CALLS = int(os.getenv("LAB5_MAX_TOOL_CALLS", "20"))
MAX_GRAPH_STEPS = int(os.getenv("LAB5_MAX_GRAPH_STEPS", "60"))
MAX_VALIDATION_RETRIES = int(os.getenv("LAB5_MAX_VALIDATION_RETRIES", "1"))
WALL_CLOCK_TIMEOUT_S = int(os.getenv("LAB5_TIMEOUT_S", "600"))

# Human-in-the-loop: pause before final answer if citations not validated
REQUIRE_CITATION_VALIDATION = True

# --- MCP servers ---
RESEARCH_MCP_SCRIPT = LAB5_ROOT / "research_mcp" / "research_server" / "server.py"
MCP_FETCH_ENABLED = os.getenv("LAB5_MCP_FETCH", "1") == "1"

# SQLite checkpointer for persistence + interrupts
CHECKPOINT_DB = LAB5_ROOT / ".data" / "checkpoints.sqlite"

# Structured JSONL run logs (one event per line inside log_*.json files)
LOGS_DIR = LAB5_ROOT / "logs"
