from __future__ import annotations

from comedienne.export import export_document, parse_output_format


def _sample_doc():
    return {
        "video": {
            "title": "Demo",
            "url": "https://www.youtube.com/watch?v=abc123",
            "id": "abc123",
        },
        "events": [
            {
                "type": "laughter",
                "start_sec": 65.0,
                "end_sec": 70.0,
                "duration_sec": 5.0,
                "intensity": 0.8,
                "confidence": 0.7,
                "relative_db": 3.0,
                "preceding_text": "Why did the chicken cross the road?",
                "notes": "",
            }
        ],
    }


def test_parse_output_format():
    assert parse_output_format("CSV") == "csv"


def test_export_json():
    text = export_document(_sample_doc(), "json")
    assert '"laughter"' in text


def test_export_csv_header():
    text = export_document(_sample_doc(), "csv")
    assert "preceding_text" in text.splitlines()[0]


def test_export_srt_and_vtt():
    srt = export_document(_sample_doc(), "srt")
    assert "-->" in srt
    vtt = export_document(_sample_doc(), "vtt")
    assert vtt.startswith("WEBVTT")


def test_export_edl_markers():
    edl = export_document(_sample_doc(), "edl")
    assert "TITLE:" in edl
    assert "laughter" in edl


def test_export_markdown_youtube_link():
    md = export_document(_sample_doc(), "markdown")
    assert "youtube.com/watch?v=abc123&t=65" in md
    assert "chicken" in md


def test_export_chapters():
    ch = export_document(_sample_doc(), "chapters")
    assert "1:05" in ch