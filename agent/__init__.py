"""Lab 5 — Literature research agent (Track A)."""

__all__ = ["build_graph", "run_research"]


def build_graph(*args, **kwargs):
    from agent.graph import build_graph as _build

    return _build(*args, **kwargs)


def run_research(*args, **kwargs):
    from agent.graph import run_research as _run

    return _run(*args, **kwargs)
