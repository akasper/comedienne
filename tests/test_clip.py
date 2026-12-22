from __future__ import annotations

from unittest.mock import patch

from comedienne.clip import cut_clips, select_top_events


def test_select_top_events_filters():
    doc = {
        "events": [
            {"type": "laughter", "start_sec": 1, "intensity": 0.2},
            {"type": "applause", "start_sec": 2, "intensity": 0.9},
            {"type": "laughter", "start_sec": 3, "intensity": 0.95},
        ]
    }
    top = select_top_events(doc, top=2, event_type="laughter", min_intensity=0.5)
    assert len(top) == 1
    assert top[0]["intensity"] == 0.95


def test_cut_clips_mock_ffmpeg(tmp_path):
    src = tmp_path / "vid.mp4"
    src.write_bytes(b"\x00\x00")
    doc = {
        "video": {"duration_sec": 30.0},
        "events": [{"type": "laughter", "start_sec": 10.0, "intensity": 0.9}],
    }
    out = tmp_path / "out"
    with patch("comedienne.clip._run_ffmpeg_cut") as mock_cut:
        manifest = cut_clips(str(src), doc, out_dir=out, top=1, audio_only=False)
    assert mock_cut.called
    assert len(manifest["clips"]) == 1