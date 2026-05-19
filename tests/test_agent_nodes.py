"""Unit tests — agent nodes and routing."""

from __future__ import annotations

import json

from langchain_core.messages import AIMessage, ToolMessage

from agent.nodes import extract_facts_node, route_after_research, route_after_validate, validate_node
from agent.state import AgentState


def test_route_after_research_to_tools():
    state: AgentState = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "arxiv_get_paper",
                        "args": {"arxiv_id": "1706.03762"},
                        "id": "c1",
                        "type": "tool_call",
                    }
                ],
            )
        ],
    }
    assert route_after_research(state) == "tools"


def test_route_after_research_to_validate():
    state: AgentState = {"messages": [AIMessage(content="done")]}
    assert route_after_research(state) == "validate"


def test_extract_facts_from_arxiv_tool_message():
    payload = {
        "found": True,
        "arxiv_id": "1706.03762",
        "paper": {
            "arxiv_id": "1706.03762",
            "title": "Attention Is All You Need",
            "abstract": "Transformer",
            "published": "2017-06-12",
        },
    }
    state: AgentState = {
        "messages": [ToolMessage(content=json.dumps(payload), tool_call_id="c1", name="arxiv_get_paper")]
    }
    out = extract_facts_node(state)
    assert len(out["facts"]) == 1
    assert out["facts"][0]["paper_id"] == "1706.03762"


def test_extract_facts_from_mcp_block_content():
    payload = {
        "found": True,
        "paper": {
            "arxiv_id": "1706.03762",
            "title": "Attention Is All You Need",
            "abstract": "Transformer",
            "published": "2017-06-12",
        },
    }
    import json

    state: AgentState = {
        "messages": [
            ToolMessage(
                content=[{"type": "text", "text": json.dumps(payload)}],
                tool_call_id="c1",
                name="arxiv_get_paper",
            )
        ],
    }
    out = extract_facts_node(state)
    assert len(out["facts"]) == 1


def test_validate_node_auto_validates_from_facts(temp_cache):
    from agent.nodes import validate_node

    state: AgentState = {
        "facts": [{"paper_id": "1706.03762", "title": "Attention", "source": "arxiv"}],
        "messages": [],
        "validation_retry_count": 0,
    }
    out = validate_node(state)
    assert out["citation_validation"]["all_valid"] is True
    assert "1706.03762" in out["validated_ids"]


def test_extract_facts_from_semantic_scholar_search():
    payload = {
        "query": "encoder-decoder",
        "sort_by": "citationCount",
        "papers": [
            {
                "paperId": "abc123",
                "title": "Paper A",
                "year": 2023,
                "citationCount": 500,
                "externalIds": {"ArXiv": "2301.00001"},
                "abstract": "seq2seq",
            },
            {
                "paperId": "def456",
                "title": "Paper B",
                "year": 2023,
                "citationCount": 100,
            },
        ],
    }
    state: AgentState = {
        "messages": [
            ToolMessage(
                content=json.dumps(payload),
                tool_call_id="c1",
                name="semantic_scholar_search",
            )
        ],
    }
    out = extract_facts_node(state)
    assert len(out["facts"]) == 2
    assert out["facts"][0]["paper_id"] == "2301.00001"
    assert out["facts"][0]["citation_count"] == 500
    assert out["facts"][0]["source"] == "semantic_scholar"


def test_validate_node_marks_all_valid_when_tool_said_so():
    validate_payload = {
        "results": [{"id": "1706.03762", "valid": True, "source": "arxiv"}],
        "valid_count": 1,
    }
    state: AgentState = {
        "facts": [{"paper_id": "1706.03762", "title": "Attention", "source": "arxiv"}],
        "messages": [
            ToolMessage(
                content=json.dumps(validate_payload),
                tool_call_id="c2",
                name="validate_citation_ids",
            )
        ],
    }
    out = validate_node(state)
    assert out["citation_validation"]["all_valid"] is True
    assert route_after_validate({**state, **out}) == "prepare_answer"
