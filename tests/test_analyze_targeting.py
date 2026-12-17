from __future__ import annotations

from unittest.mock import patch

import httpx
import numpy as np
import pytest
import respx
from scipy.io import wavfile

from comedienne.analyze import analyze_source
from comedienne.cache import AnalysisCache
from comedienne.chapters import ChapterSelectionError
from comedienne.config import AnalyzeParams
from comedienne.signal import SAMPLE_RATE
from comedienne.targeting import TargetingPlan


@respx.mock
def test_analyze_with_chapter_filter_limits_windows(tmp_path):
    host = "http://127.0.0.1:9"
    respx.get(f"{host}/api/version").mock(
        return_value=httpx.Response(200, json={"version": "0.40.23"})
    )
    respx.post(f"{host}/v1/systemone").mock(
        return_value=httpx.Response(
            200,
            json={"answers": {"laughter": {"noul": 0.0}, "applause": {"noul": 0.0}}},
        )
    )

    duration = 60.0
    n = int(duration * SAMPLE_RATE)
    samples = np.zeros(n, dtype=np.float32)
    wav_path = tmp_path / "video.wav"
    wavfile.write(wav_path, SAMPLE_RATE, (samples * 32767).astype(np.int16))

    from comedienne.segments import TimeSegment

    plan = TargetingPlan(
        normalize_start=10.0,
        normalize_end=20.0,
        time_offset=10.0,
        target_segments_absolute=[TimeSegment(10.0, 20.0, "Talk")],
        chapter_segments_absolute=[TimeSegment(10.0, 20.0, "Talk")],
        speaker_segments_absolute=[],
        metadata={"full_duration_sec": duration},
        source_media_path=wav_path,
    )

    cache = AnalysisCache(tmp_path / "cache")
    params = AnalyzeParams(
        window_sec=5.0,
        hop_sec=5.0,
        chapter_patterns=["talk"],
        use_prefilter=False,
    )

    with (
        patch("comedienne.analyze.resolve_targeting", return_value=plan),
        patch("comedienne.analyze.read_wav_segment", return_value=b"RIFFfake"),
    ):
        doc = analyze_source(
            str(wav_path),
            model="d1-omni:600m",
            ollama_host=host,
            params=params,
            cache=cache,
            backend="systemone",
        )

    assert doc["stats"]["prefiltered_windows"] <= doc["stats"]["total_windows"]
    assert "targeting" in doc["stats"]
    assert doc["video"]["analysis_slice_sec"]["start"] == 10.0


def test_analyze_chapter_miss_propagates(tmp_path):
    wav_path = tmp_path / "video.wav"
    wavfile.write(wav_path, SAMPLE_RATE, np.zeros(SAMPLE_RATE, dtype=np.int16))

    params = AnalyzeParams(chapter_patterns=["missing"])
    with patch(
        "comedienne.analyze.resolve_targeting",
        side_effect=ChapterSelectionError("no match"),
    ), pytest.raises(ChapterSelectionError):
        analyze_source(
            str(wav_path),
            model="d1-omni:600m",
            params=params,
            cache=AnalysisCache(tmp_path / "c", enabled=False),
            backend="systemone",
        )