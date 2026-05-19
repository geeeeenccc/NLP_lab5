"""Qwen3.5-4B LLM factory — Ollama / vLLM / OpenAI-compatible API."""

from __future__ import annotations

import os

from agent.config import (
    LLM_EXTRA_BODY,
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
    LLM_TOP_P,
    MODEL_ID,
    OLLAMA_BASE_URL,
    OLLAMA_DEFAULT_MODEL,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
)


def _use_ollama() -> bool:
    """Ollama is the default unless OPENAI_BASE_URL points to another server."""
    v = os.getenv("LAB5_USE_OLLAMA", "").strip().lower()
    if v in ("0", "false", "no"):
        return False
    if v in ("1", "true", "yes", "ollama"):
        return True
    base = os.getenv("OPENAI_BASE_URL", OPENAI_BASE_URL).strip()
    if base and not _is_ollama_url(base):
        return False
    return True


def _is_ollama_url(base_url: str) -> bool:
    u = base_url.lower()
    return "11434" in u or "ollama" in u


def llm_setup_hint() -> str:
    return (
        "LLM not available. Default is Ollama @ localhost:11434.\n\n"
        "  1. Install: https://ollama.com/download/windows\n"
        "  2. ollama pull qwen3.5:4b\n"
        "  3. Keep Ollama running, then:\n"
        '       py -m agent --no-fetch "What is arXiv paper 1706.03762 about?"\n\n'
        "Optional vLLM (Linux/WSL): set OPENAI_BASE_URL=http://localhost:8000/v1\n"
        "MCP without LLM: py -m agent --list-tools"
    )


def is_llm_configured() -> bool:
    if _use_ollama():
        return True
    return bool(os.getenv("OPENAI_BASE_URL", OPENAI_BASE_URL).strip())


def resolve_llm_endpoint() -> tuple[str, str, str]:
    """Return (base_url, model_id, api_key)."""
    if _use_ollama():
        return (
            os.getenv("OPENAI_BASE_URL", OLLAMA_BASE_URL).strip() or OLLAMA_BASE_URL,
            os.getenv("LAB5_MODEL_ID", OLLAMA_DEFAULT_MODEL),
            os.getenv("OPENAI_API_KEY", "ollama"),
        )
    base_url = os.getenv("OPENAI_BASE_URL", OPENAI_BASE_URL).strip()
    return (
        base_url,
        os.getenv("LAB5_MODEL_ID", MODEL_ID),
        os.getenv("OPENAI_API_KEY", OPENAI_API_KEY),
    )


def get_chat_model():
    """
    Returns a LangChain chat model for Qwen3.5-4B.

    Priority:
      1. Ollama (default) or OPENAI_BASE_URL → ChatOpenAI
      2. CUDA + langchain-huggingface (optional)
    """
    base_url, model_id, api_key = resolve_llm_endpoint()

    if not base_url and not _use_ollama():
        try:
            import torch

            if torch.cuda.is_available():
                base_url = ""  # fall through to HF below
            else:
                raise RuntimeError(llm_setup_hint())
        except ImportError:
            raise RuntimeError(llm_setup_hint()) from None

    if base_url or _use_ollama():
        from langchain_openai import ChatOpenAI

        kwargs: dict = {
            "model": model_id,
            "base_url": base_url.rstrip("/"),
            "api_key": api_key,
            "temperature": LLM_TEMPERATURE,
            "top_p": LLM_TOP_P,
            "max_tokens": LLM_MAX_TOKENS,
        }
        # vLLM understands Qwen thinking flags; Ollama does not
        if not _is_ollama_url(base_url):
            kwargs["model_kwargs"] = {"extra_body": LLM_EXTRA_BODY}

        return ChatOpenAI(**kwargs)

    # Local HuggingFace fallback (CUDA)
    try:
        import torch
        from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

        if not torch.cuda.is_available():
            raise RuntimeError(llm_setup_hint())

        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=min(LLM_MAX_TOKENS, 2048),
            do_sample=True,
            temperature=LLM_TEMPERATURE,
            top_p=LLM_TOP_P,
        )
        return ChatHuggingFace(pipeline=HuggingFacePipeline(pipeline=pipe))
    except ImportError as e:
        raise RuntimeError(llm_setup_hint()) from e
