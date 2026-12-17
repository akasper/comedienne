from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from scipy.io import wavfile

from comedienne.cache import (
    URL_SLICE_INGEST_VERSION,
    AnalysisCache,
    normalized_wav_is_valid,
    source_fingerprint,
    url_download_fingerprint,
)
from comedienne.ingest import EmptyAudioError, ingest_url, prepare_normalized_wav
from comedienne.signal import SAMPLE_RATE


def _write_wav(path: Path, duration_sec: float) -> None:
    n = int(duration_sec * SAMPLE_RATE)
    samples = np.zeros(n, dtype=np.int16)
    wavfile.write(path, SAMPLE_RATE, samples)


@patch("comedienne.ingest.normalize_audio")
def test_url_slice_uses_ffmpeg_like_local(mock_norm: MagicMock, tmp_path: Path):
    cache = AnalysisCache(tmp_path / "cache")
    raw = tmp_path / "raw.wav"
    _write_wav(raw, 5380.0)

    def fake_norm(
        inp: Path,
        out: Path,
        *,
        start_sec: float | None = None,
        end_sec: float | None = None,
    ) -> None:
        dur = (end_sec or 5380.0) - (start_sec or 0.0)
        _write_wav(out, dur)

    mock_norm.side_effect = fake_norm

    with patch("comedienne.ingest.ingest_url", return_value=(raw, _video_info(duration=5380.0))):
        wav, info, fp = prepare_normalized_wav(
            "https://example.com/watch?v=abc",
            cache,
            start_sec=4290.0,
            end_sec=4450.0,
        )

    mock_norm.assert_called_once()
    assert mock_norm.call_args.kwargs["start_sec"] == 4290.0
    assert mock_norm.call_args.kwargs["end_sec"] == 4450.0
    assert normalized_wav_is_valid(wav)
    assert info.duration_sec == 5380.0
    assert fp == source_fingerprint(
        "https://example.com/watch?v=abc", None, start_sec=4290.0, end_sec=4450.0
    )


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


def test_url_slice_fingerprint_bumped_from_legacy_section_ingest():
    url = "https://www.youtube.com/watch?v=AGoYyM3oJEw"
    new_fp = source_fingerprint(url, None, start_sec=4290.0, end_sec=4450.0)
    old_style = _legacy_url_slice_fingerprint(url, 4290.0, 4450.0)
    assert new_fp != old_style
    assert URL_SLICE_INGEST_VERSION == "2"


@patch("comedienne.ingest.subprocess.run")
def test_ingest_url_does_not_use_download_sections(mock_run: MagicMock, tmp_path: Path):
    raw = tmp_path / "vid.wav"
    _write_wav(raw, 10.0)
    info_json = tmp_path / "vid.info.json"
    info_json.write_text(
        '{"id": "vid", "title": "t", "duration": 10, "webpage_url": "https://x/y"}'
    )

    def fake_run(cmd, **kwargs):
        assert "--download-sections" not in cmd
        assert "--extract-audio" not in cmd
        assert "--audio-format" not in cmd
        proc = MagicMock()
        proc.returncode = 0
        proc.stdout = f"{raw}\n"
        proc.stderr = ""
        return proc

    mock_run.side_effect = fake_run
    path, info = ingest_url("https://example.com/watch?v=vid", tmp_path)
    assert path == raw
    assert info.id == "vid"


@patch("comedienne.ingest.normalize_audio")
@patch("comedienne.ingest.ingest_url")
def test_url_raw_download_cached_as_compressed_across_slices(
    mock_ingest: MagicMock, mock_norm: MagicMock, tmp_path: Path
):
    cache = AnalysisCache(tmp_path / "cache")
    raw = tmp_path / "raw.m4a"
    raw.write_bytes(b"\x00" * 4096)
    mock_ingest.return_value = (raw, _video_info(duration=500.0))

    def fake_norm(
        inp: Path,
        out: Path,
        *,
        start_sec: float | None = None,
        end_sec: float | None = None,
    ) -> None:
        dur = (end_sec or 500.0) - (start_sec or 0.0)
        _write_wav(out, dur)

    mock_norm.side_effect = fake_norm
    url = "https://example.com/watch?v=abc"

    prepare_normalized_wav(url, cache, start_sec=10.0, end_sec=20.0)
    prepare_normalized_wav(url, cache, start_sec=30.0, end_sec=40.0)

    mock_ingest.assert_called_once()
    dl_fp = url_download_fingerprint(url)
    cached = cache.find_raw_audio(dl_fp)
    assert cached is not None
    assert cached.suffix == ".m4a"
    assert cached.stat().st_size == 4096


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


def _legacy_url_slice_fingerprint(url: str, start: float, end: float) -> str:
    import hashlib

    payload = f"url:{url}:slice:{start}:{end}"
    return hashlib.sha256(payload.encode()).hexdigest()[:16]