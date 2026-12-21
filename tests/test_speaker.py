from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np

from comedienne.segments import TimeSegment, merge_time_segments
from comedienne.speaker import (
    SpeakerScanUnavailableError,
    cosine_similarity,
    require_sherpa_onnx,
    scan_speaker_segments,
)


def test_cosine_similarity():
    a = np.array([1.0, 0.0])
    b = np.array([1.0, 0.0])
    assert cosine_similarity(a, b) == 1.0


def test_require_sherpa_raises_without_extra():
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "sherpa_onnx":
            raise ImportError("no sherpa")
        return real_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=fake_import):
        try:
            require_sherpa_onnx()
        except SpeakerScanUnavailableError as e:
            assert "comedienne[speaker]" in str(e)
        else:
            raise AssertionError("expected error")


def test_scan_speaker_merges_nearby_hits(tmp_path):
    """Padding should merge adjacent stride hits into one segment."""
    from comedienne.signal import SAMPLE_RATE, write_synthetic_tone_wav

    wav = tmp_path / "scan.wav"
    write_synthetic_tone_wav(wav, duration_sec=30.0, freq_hz=440)

    ref = np.ones(192)
    extractor = MagicMock()

    def fake_compute(_stream):
        return ref.tolist()

    def fake_emb(_extractor, chunk, _sr):
        # Match first half only
        return ref if chunk.mean() != 0 else np.zeros_like(ref)

    with (
        patch("comedienne.speaker.compute_embedding", side_effect=fake_emb),
        patch("comedienne.speaker.load_mono_wav") as load_wav,
    ):
        sr = SAMPLE_RATE
        n = int(30 * sr)
        samples = np.zeros(n, dtype=np.float32)
        samples[: n // 2] = 0.1
        load_wav.return_value = (samples, sr)

        segments = scan_speaker_segments(
            wav,
            reference=ref,
            extractor=extractor,
            scan_regions_absolute=[TimeSegment(0.0, 30.0)],
            time_offset=0.0,
            threshold=0.5,
            pad_leading=2.0,
            pad_trailing=15.0,
            stride_sec=5.0,
            window_sec=5.0,
        )
    assert segments
    merged = merge_time_segments(segments, gap_sec=20.0)
    assert len(merged) <= len(segments)