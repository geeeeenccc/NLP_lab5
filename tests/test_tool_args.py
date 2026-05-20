"""Tests for tool argument normalization."""

from agent.tool_args import (
    coerce_str_list,
    normalize_tool_arguments,
    normalize_validate_citation_ids_args,
)


def test_coerce_json_string_list():
    assert coerce_str_list('["1706.03762", "1810.04805"]') == [
        "1706.03762",
        "1810.04805",
    ]


def test_coerce_scalar_string():
    assert coerce_str_list("1706.03762") == ["1706.03762"]


def test_ids_alias_to_citation_ids():
    out = normalize_validate_citation_ids_args({"ids": '["1706.03762"]'})
    assert out == {"citation_ids": ["1706.03762"]}
    assert "ids" not in out


def test_validate_tool_name_prefix():
    out = normalize_tool_arguments(
        "research_validate_citation_ids",
        {"ids": ["1706.03762"]},
    )
    assert out["citation_ids"] == ["1706.03762"]
