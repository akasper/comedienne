from __future__ import annotations

from pathlib import Path

from comedienne.cache import AnalysisCache, source_fingerprint, window_cache_key


def test_window_cache_roundtrip(tmp_path: Path):
    cache = AnalysisCache(tmp_path)
    key = window_cache_key("fp", "m", 10, 5, 0, 10, "chat")
    assert cache.get_window_result(key) is None
    cache.set_window_result(key, {"laughter_score": 0.9})
    got = cache.get_window_result(key)
    assert got["laughter_score"] == 0.9


def test_source_fingerprint_file(tmp_path: Path):
    p = tmp_path / "a.wav"
    p.write_bytes(b"x" * 100)
    fp1 = source_fingerprint(str(p), p)
    fp2 = source_fingerprint(str(p), p)
    assert fp1 == fp2


def test_source_fingerprint_slice_differs(tmp_path: Path):
    p = tmp_path / "a.wav"
    p.write_bytes(b"x" * 100)
    full = source_fingerprint(str(p), p)
    sliced = source_fingerprint(str(p), p, start_sec=10.0, end_sec=60.0)
    assert full != sliced


def test_source_fingerprint_url_slice_differs_from_full():
    url = "https://example.com/v"
    full_url = source_fingerprint(url, None)
    sliced_url = source_fingerprint(url, None, start_sec=1.0, end_sec=2.0)
    assert full_url != sliced_url


def test_disabled_cache(tmp_path: Path):
    cache = AnalysisCache(tmp_path, enabled=False)
    key = "k"
    cache.set_window_result(key, {"a": 1})
    assert cache.get_window_result(key) is None