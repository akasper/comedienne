from __future__ import annotations

import asyncio
from unittest.mock import patch

from comedienne.mcp_server import _build_mcp


def test_mcp_tools_registered():
    mcp = _build_mcp()
    tools = asyncio.run(mcp.list_tools())
    tool_names = {t.name for t in tools}
    assert "analyze_video" in tool_names
    assert "list_models" in tool_names
    assert "self_test" in tool_names
    assert "list_chapters" in tool_names
    assert "doctor" in tool_names
    assert "clip_highlights" in tool_names
    assert "batch_analyze" in tool_names


def test_analyze_video_tool_accepts_events_preset():
    mcp = _build_mcp()
    tools = asyncio.run(mcp.list_tools())
    analyze = next(t for t in tools if t.name == "analyze_video")
    schema = analyze.parameters
    props = schema.get("properties", {})
    assert "events" in props
    assert "preset" in props
    assert "with_captions" in props
    assert "output_format" in props


def test_analyze_video_tool():
    mcp = _build_mcp()
    fake_doc = {"schema_version": "1.0", "events": []}
    with patch("comedienne.mcp_server.analyze_source", return_value=fake_doc):
        out = asyncio.run(
            mcp.call_tool(
                "analyze_video",
                {"url": "file.wav"},
            )
        )
    assert out is not None