from __future__ import annotations

import json
from unittest.mock import patch

import httpx
import numpy as np
import respx
from scipy.io import wavfile

from comedienne.analyze import analyze_source
from comedienne.cache import AnalysisCache
from comedienne.config import AnalyzeParams
from comedienne.events import WindowHit, merge_window_hits
from comedienne.signal import SAMPLE_RATE, compute_envelope


def test_merge_window_hits_respects_envelope_time_offset():
    """Absolute event times must not collapse to the end of a slice-relative envelope."""
    sr = SAMPLE_RATE
    slice_len_sec = 160.0
    n = int(slice_len_sec * sr)
    samples = np.random.default_rng(0).normal(0, 0.005, n).astype(np.float32)
    # Loud burst at 16 s within the slice (absolute 4316 when offset is 4300).
    burst_start = int(16.0 * sr)
    burst_end = int(17.5 * sr)
    t = np.linspace(0, 1.5, burst_end - burst_start, endpoint=False)
    samples[burst_start:burst_end] = 0.8 * np.sin(2 * np.pi * 220 * t)
    env = compute_envelope(samples, sr)

    offset = 4300.0
    hits = [
        WindowHit("laughter", 4315.0, 4318.0, 0.95, 0.9, "ha"),
    ]
    events = merge_window_hits(hits, env, envelope_time_offset=offset, min_confidence=0.5)

    assert len(events) == 1
    ev = events[0]
    assert ev["start_sec"] > offset + 10
    assert ev["end_sec"] < offset + 25
    assert ev["end_sec"] < offset + slice_len_sec - 1
    assert ev["relative_db"] > 1.0


@respx.mock
def test_analyze_sliced_local_events_use_original_timestamps(tmp_path):
    host = "http://127.0.0.1:9"
    respx.get(f"{host}/api/version").mock(
        return_value=httpx.Response(200, json={"version": "0.40.23"})
    )
    respx.post(f"{host}/v1/systemone").mock(
        return_value=httpx.Response(
            200,
            json={"answers": {"laughter": {"noul": 0.95}, "applause": {"noul": 0.0}}},
        )
    )

    # 200 s file; slice [100, 115) leaves a 15 s clip with burst at 2 s (absolute ~102).
    duration = 200.0
    n = int(duration * SAMPLE_RATE)
    samples = np.zeros(n, dtype=np.float32)
    abs_burst = 102.0
    b0 = int(abs_burst * SAMPLE_RATE)
    b1 = int((abs_burst + 1.5) * SAMPLE_RATE)
    t = np.linspace(0, 1.5, b1 - b0, endpoint=False)
    samples[b0:b1] = 0.3 * np.sin(2 * np.pi * 330 * t)
    wav_path = tmp_path / "long.wav"
    wavfile.write(wav_path, SAMPLE_RATE, (samples * 32767).astype(np.int16))

    cache = AnalysisCache(tmp_path / "cache")
    params = AnalyzeParams(
        window_sec=1.0,
        hop_sec=1.0,
        min_confidence=0.5,
        use_prefilter=False,
        start_sec=100.0,
        end_sec=115.0,
    )

    with patch("comedienne.analyze.read_wav_segment", return_value=b"RIFFfake"):
        doc = analyze_source(
            str(wav_path),
            model="d1-omni:600m",
            backend="systemone",
            ollama_host=host,
            params=params,
            cache=cache,
        )

    assert doc["video"]["analysis_slice_sec"]["start"] == 100.0
    assert doc["video"]["analysis_slice_sec"]["duration"] == 15.0
    laughter = [e for e in doc["events"] if e["type"] == "laughter"]
    assert laughter, json.dumps(doc["events"])
    assert all(e["start_sec"] >= 100.0 and e["end_sec"] <= 115.0 for e in laughter)
    assert any(e["start_sec"] < 110.0 for e in laughter)
    rel_dbs = {e["relative_db"] for e in laughter}
    assert len(rel_dbs) >= 1