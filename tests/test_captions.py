from __future__ import annotations

from comedienne.captions import (
    CaptionSegment,
    CaptionTrack,
    attach_preceding_text,
    load_captions_file,
    parse_srt,
    parse_vtt,
    preceding_text_for_time,
)

SAMPLE_VTT = """WEBVTT

00:00:01.000 --> 00:00:04.000
Hello crowd

00:00:05.000 --> 00:00:08.000
Tell me a joke

00:00:10.000 --> 00:00:12.000
Laugh line here
"""

SAMPLE_SRT = """1
00:00:01,000 --> 00:00:04,000
Hello crowd

2
00:00:05,000 --> 00:00:08,000
Tell me a joke
"""


def test_parse_vtt_segments():
    segs = parse_vtt(SAMPLE_VTT)
    assert len(segs) == 3
    assert segs[0].text == "Hello crowd"


def test_parse_srt_segments():
    segs = parse_srt(SAMPLE_SRT)
    assert len(segs) >= 2


def test_preceding_text_window(tmp_path):
    segs = parse_vtt(SAMPLE_VTT)
    text = preceding_text_for_time(segs, event_start=10.0, window_sec=20.0)
    assert "Tell me a joke" in text
    assert "Hello crowd" in text
    assert "Laugh line" not in text


def test_dedup_preceding_text():
    segs = [
        CaptionSegment(0, 5, "Same"),
        CaptionSegment(5, 10, "Same"),
        CaptionSegment(5, 10, "Other"),
    ]
    text = preceding_text_for_time(segs, 12.0, 20.0)
    assert text.count("Same") == 1


def test_attach_preceding_text_null_without_track():
    events = [{"start_sec": 1.0, "type": "laughter"}]
    attach_preceding_text(events, None, caption_window=20.0)
    assert events[0]["preceding_text"] is None


def test_load_captions_file_vtt(tmp_path):
    p = tmp_path / "subs.vtt"
    p.write_text(SAMPLE_VTT)
    track = load_captions_file(p)
    assert len(track.segments) == 3


def test_attach_with_track():
    track = CaptionTrack(segments=parse_vtt(SAMPLE_VTT))
    events = [{"start_sec": 10.5, "type": "laughter"}]
    attach_preceding_text(events, track, caption_window=20.0)
    assert events[0]["preceding_text"] is not None