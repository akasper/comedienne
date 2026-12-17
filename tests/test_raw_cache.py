from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from scipy.io import wavfile

from comedienne.cache import AnalysisCache, url_download_fingerprint
from comedienne.ingest import prepare_normalized_wav
from comedienne.signal import SAMPLE_RATE


def _write_wav(path: Path, duration_sec: float) -> None:
    n = int(duration_sec * SAMPLE_RATE)
    samples = np.zeros(n, dtype=np.int16)
    wavfile.write(path, SAMPLE_RATE, samples)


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


@patch("comedienne.ingest.normalize_audio")
@patch("comedienne.ingest.ingest_url")
def test_no_raw_cache_skips_raw_persistence(
    mock_ingest: MagicMock, mock_norm: MagicMock, tmp_path: Path
):
    cache = AnalysisCache(tmp_path / "cache", keep_raw_cache=False)
    raw = tmp_path / "dl.webm"
    raw.write_bytes(b"x" * 1000)
    mock_ingest.return_value = (raw, _video_info(duration=120.0))

    def fake_norm(inp: Path, out: Path, **kwargs) -> None:
        _write_wav(out, 60.0)

    mock_norm.side_effect = fake_norm
    url = "https://example.com/watch?v=abc"
    prepare_normalized_wav(url, cache)

    dl_fp = url_download_fingerprint(url)
    assert cache.find_raw_audio(dl_fp) is None
    assert not (cache.root / "raw").exists() or list((cache.root / "raw").glob("*")) == []


@patch("comedienne.ingest.normalize_audio")
@patch("comedienne.ingest.ingest_url")
def test_no_cache_leaves_no_raw_files(
    mock_ingest: MagicMock, mock_norm: MagicMock, tmp_path: Path
):
    cache = AnalysisCache(tmp_path / "cache", enabled=False)
    raw = tmp_path / "dl.m4a"
    raw.write_bytes(b"y" * 500)
    mock_ingest.return_value = (raw, _video_info(duration=90.0))

    def fake_norm(inp: Path, out: Path, **kwargs) -> None:
        _write_wav(out, 90.0)

    mock_norm.side_effect = fake_norm
    prepare_normalized_wav("https://example.com/v", cache)
    assert not (cache.root / "raw").exists()


def test_cache_info_and_clear(tmp_path: Path):
    cache = AnalysisCache(tmp_path / "cache")
    raw_dir = cache.root / "raw"
    raw_dir.mkdir(parents=True)
    (raw_dir / "a.m4a").write_bytes(b"1" * 100)
    (raw_dir / "a.meta.json").write_text("{}")
    audio_dir = cache.root / "audio"
    audio_dir.mkdir(parents=True)
    (audio_dir / "b.wav").write_bytes(b"2" * 50)
    win_dir = cache.root / "windows"
    win_dir.mkdir(parents=True)
    (win_dir / "c.json").write_text("{}")

    info = cache.cache_info()
    assert info["raw"]["files"] == 2
    assert info["raw"]["bytes"] == 100 + len("{}")
    assert info["audio"]["files"] == 1
    total = info["raw"]["bytes"] + info["audio"]["bytes"] + info["windows"]["bytes"]
    assert info["total_bytes"] == total

    removed_all = cache.clear_cache()
    assert removed_all["raw"] == 2
    assert removed_all["audio"] == 1
    assert removed_all["windows"] == 1
    assert cache.cache_info()["total_bytes"] == 0

    (raw_dir / "only.m4a").write_bytes(b"z" * 10)
    removed_raw = cache.clear_cache(raw_only=True)
    assert removed_raw["audio"] == 0
    assert removed_raw["raw"] == 1
    assert cache.cache_info()["audio"]["files"] == 0