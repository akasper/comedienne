from __future__ import annotations

from unittest.mock import patch

import pytest

from comedienne.chapters import (
    Chapter,
    ChapterSelectionError,
    chapters_from_info,
    filter_chapters,
    pattern_matches,
    resolve_chapter_segments,
)


def test_pattern_matches_substring_and_regex():
    assert pattern_matches("Opening Worship", "worship")
    assert pattern_matches("Intro", "^Intro$")
    assert not pattern_matches("Sermon", "worship")


def test_chapters_from_info_end_times():
    meta = {
        "chapters": [
            {"title": "A", "start_time": 0},
            {"title": "B", "start_time": 60},
        ],
        "duration": 120,
    }
    ch = chapters_from_info(meta, duration_sec=120)
    assert len(ch) == 2
    assert ch[0].end_sec == 60
    assert ch[1].end_sec == 120


def test_filter_chapters_include_exclude():
    chapters = [
        Chapter("Worship", 0, 60),
        Chapter("Sermon", 60, 120),
        Chapter("Announcements", 120, 180),
    ]
    inc = filter_chapters(chapters, include_patterns=["sermon"], exclude_patterns=[])
    assert len(inc) == 1
    assert inc[0].title == "Sermon"

    exc = filter_chapters(chapters, include_patterns=[], exclude_patterns=["worship"])
    assert len(exc) == 2
    assert all("Worship" not in c.title for c in exc)


def test_resolve_chapter_requires_metadata_when_include():
    meta = {"id": "x", "title": "t", "duration": 100, "chapters": []}

    def fake_dump(*_a, **_k):
        return meta

    with (
        patch("comedienne.chapters._run_ytdlp_dump_json", side_effect=fake_dump),
        pytest.raises(ChapterSelectionError, match="No chapters found"),
    ):
        resolve_chapter_segments(
            "https://example.com/v",
            include_patterns=["sermon"],
            exclude_patterns=[],
            bounds_start=None,
            bounds_end=None,
        )


def test_resolve_chapter_skip_without_metadata_warns():
    meta = {"id": "x", "title": "t", "duration": 100}

    with patch("comedienne.chapters._run_ytdlp_dump_json", return_value=meta):
        _info, _all, segments, notes = resolve_chapter_segments(
            "https://example.com/v",
            include_patterns=[],
            exclude_patterns=["ads"],
            bounds_start=None,
            bounds_end=None,
        )
    assert notes.get("skip_chapter_no_metadata") is True
    assert segments == []


def test_resolve_chapter_zero_match_raises():
    meta = {
        "id": "x",
        "title": "t",
        "duration": 100,
        "chapters": [{"title": "Intro", "start_time": 0}],
    }
    with (
        patch("comedienne.chapters._run_ytdlp_dump_json", return_value=meta),
        pytest.raises(ChapterSelectionError, match="No chapters matched"),
    ):
        resolve_chapter_segments(
            "https://example.com/v",
            include_patterns=["sermon"],
            exclude_patterns=[],
            bounds_start=None,
            bounds_end=None,
        )