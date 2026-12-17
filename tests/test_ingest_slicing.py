from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from scipy.io import wavfile

from comedienne.cache import AnalysisCache, normalized_wav_is_valid
from comedienne.ingest import EmptyAudioError, prepare_normalized_wav
from comedienne.signal import SAMPLE_RATE


def _write_wav(path: Path, duration_sec: float) -> None:
    n = int(duration_sec * SAMPLE_RATE)
    samples = np.zeros(n, dtype=np.int16)
    wavfile.write(path, SAMPLE_RATE, samples)


@patch("comedienne.ingest.normalize_audio")
def test_url_section_skips_ffmpeg_reseek(mock_norm: MagicMock, tmp_path: Path):
    cache = AnalysisCache(tmp_path / "cache")
    raw = tmp_path / "raw.wav"
    _write_wav(raw, 160.0)

    def fake_norm(inp: Path, out: Path, **kwargs) -> None:
        _write_wav(out, 160.0)

    mock_norm.side_effect = fake_norm

    with patch("comedienne.ingest.ingest_url", return_value=(raw, _video_info(duration=5380.0))):
        wav, info, fp = prepare_normalized_wav(
            "https://example.com/watch?v=abc",
            cache,
            start_sec=4290.0,
            end_sec=4450.0,
        )

    mock_norm.assert_called_once()
    _, call_kwargs = mock_norm.call_args
    assert call_kwargs == {}
    assert normalized_wav_is_valid(wav)
    assert info.duration_sec == 5380.0


@patch("comedienne.ingest.normalize_audio")
def test_local_file_applies_ffmpeg_slice(mock_norm: MagicMock, tmp_path: Path):
    cache = AnalysisCache(tmp_path / "cache")
    local = tmp_path / "full.wav"
    _write_wav(local, 200.0)

    def fake_norm(
        inp: Path,
        out: Path,
        *,
        start_sec: float | None = None,
        end_sec: float | None = None,
    ) -> None:
        dur = (end_sec or 200.0) - (start_sec or 0.0)
        _write_wav(out, dur)

    mock_norm.side_effect = fake_norm

    wav, _, _ = prepare_normalized_wav(
        str(local),
        cache,
        start_sec=10.0,
        end_sec=40.0,
    )

    mock_norm.assert_called_once()
    assert mock_norm.call_args.kwargs["start_sec"] == 10.0
    assert mock_norm.call_args.kwargs["end_sec"] == 40.0
    assert normalized_wav_is_valid(wav)


def test_empty_normalized_wav_not_cached(tmp_path: Path):
    cache = AnalysisCache(tmp_path / "cache")
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"RIFF" + b"\x00" * 74)  # header-only-ish artifact

    with pytest.raises(EmptyAudioError):
        cache.store_normalized("fp1", empty)

    assert not cache.has_normalized("fp1")


def _video_info(duration: float):
    from comedienne.ingest import VideoInfo

    return VideoInfo(
        url="https://example.com/watch?v=abc",
        id="abc",
        title="t",
        uploader="u",
        duration_sec=duration,
        extractor="youtube",
    )