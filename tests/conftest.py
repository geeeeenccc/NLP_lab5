"""Pytest fixtures — Lab 5."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("LAB5_DISABLE_LOG", "1")

LAB5_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB5_ROOT))

from research_mcp.research_server.cache import RequestCache  # noqa: E402
from tests.helpers import seed_arxiv_not_found, seed_arxiv_paper  # noqa: E402


@pytest.fixture(scope="session")
def lab5_root() -> Path:
    return LAB5_ROOT


@pytest.fixture(scope="session")
def shared_cache(lab5_root: Path) -> RequestCache:
    """Disk cache used by MCP server subprocess (same path as production)."""
    cache_dir = lab5_root / ".cache" / "research_mcp"
    cache = RequestCache(cache_dir=cache_dir)
    seed_arxiv_paper(cache)
    seed_arxiv_not_found(cache, "9999.99999")
    return cache


@pytest.fixture
def temp_notes_dir(tmp_path: Path):
    return tmp_path / "notes"


@pytest.fixture
def temp_cache(tmp_path: Path) -> RequestCache:
    cache = RequestCache(cache_dir=tmp_path / "cache")
    seed_arxiv_paper(cache)
    seed_arxiv_not_found(cache, "9999.99999")
    return cache
