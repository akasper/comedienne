"""Resumable on-disk cache for normalized audio and per-window classifications."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from platformdirs import user_cache_dir

from comedienne.ingest import wav_frame_count

CACHE_SCHEMA = "1"

# Bumped when URL slice ingest changes (v1: yt-dlp --download-sections; v2: full download + ffmpeg).
URL_SLICE_INGEST_VERSION = "2"

# Minimum on-disk size for a valid 16 kHz mono s16 WAV with at least one sample.
_MIN_VALID_WAV_BYTES = 46


def default_cache_dir() -> Path:
    return Path(user_cache_dir("comedienne", appauthor="akasper"))


def _sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def source_fingerprint(
    source: str,
    path: Path | None,
    *,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> str:
    if path and path.is_file():
        stat = path.stat()
        payload = f"file:{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    else:
        payload = f"url:{source}"
    if start_sec is not None or end_sec is not None:
        payload += f":slice:{start_sec}:{end_sec}"
        if path is None:
            payload += f":ingest:{URL_SLICE_INGEST_VERSION}"
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def url_download_fingerprint(source: str) -> str:
    """Stable key for caching full audio downloaded from a URL (no time slice)."""
    payload = f"url:{source}:download"
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def window_cache_key(
    fingerprint: str,
    model: str,
    window_sec: float,
    hop_sec: float,
    start: float,
    end: float,
    backend: str,
) -> str:
    raw = f"{fingerprint}|{model}|{backend}|{window_sec}|{hop_sec}|{start:.3f}|{end:.3f}"
    return hashlib.sha256(raw.encode()).hexdigest()


def normalized_wav_is_valid(path: Path) -> bool:
    if not path.is_file():
        return False
    if path.stat().st_size < _MIN_VALID_WAV_BYTES:
        return False
    return wav_frame_count(path) > 0


class AnalysisCache:
    def __init__(self, root: Path | None, *, enabled: bool = True) -> None:
        self.enabled = enabled
        self.root = root or default_cache_dir()
        if self.enabled:
            self.root.mkdir(parents=True, exist_ok=True)
        self._audio_dir = self.root / "audio"
        self._raw_dir = self.root / "raw"
        self._windows_dir = self.root / "windows"

    def raw_audio_metadata_path(self, download_fp: str) -> Path:
        return self._raw_dir / f"{download_fp}.meta.json"

    def find_raw_audio(self, download_fp: str) -> Path | None:
        if not self.enabled or not self._raw_dir.is_dir():
            return None
        for path in self._raw_dir.glob(f"{download_fp}.*"):
            if path.suffix.lower() in {
                ".wav",
                ".m4a",
                ".webm",
                ".opus",
                ".mp3",
                ".ogg",
                ".flac",
            } and path.is_file() and path.stat().st_size > 0:
                return path
        return None

    def store_raw_audio(self, download_fp: str, audio_path: Path, meta: dict[str, Any]) -> Path:
        if not self.enabled:
            return audio_path
        self._raw_dir.mkdir(parents=True, exist_ok=True)
        dest = self._raw_dir / f"{download_fp}{audio_path.suffix.lower()}"
        if audio_path.resolve() != dest.resolve():
            shutil.copy2(audio_path, dest)
        self.raw_audio_metadata_path(download_fp).write_text(
            json.dumps(meta, indent=2, sort_keys=True)
        )
        return dest

    def load_raw_metadata(self, download_fp: str) -> dict[str, Any] | None:
        mp = self.raw_audio_metadata_path(download_fp)
        if not mp.is_file():
            return None
        return json.loads(mp.read_text())

    def normalized_audio_path(self, fingerprint: str) -> Path:
        return self._audio_dir / f"{fingerprint}.wav"

    def metadata_path(self, fingerprint: str) -> Path:
        return self._audio_dir / f"{fingerprint}.meta.json"

    def has_normalized(self, fingerprint: str) -> bool:
        return normalized_wav_is_valid(self.normalized_audio_path(fingerprint))

    def load_metadata(self, fingerprint: str) -> dict[str, Any] | None:
        mp = self.metadata_path(fingerprint)
        if not mp.is_file():
            return None
        return json.loads(mp.read_text())

    def save_metadata(self, fingerprint: str, meta: dict[str, Any]) -> None:
        if not self.enabled:
            return
        self._audio_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_path(fingerprint).write_text(json.dumps(meta, indent=2, sort_keys=True))

    def store_normalized(self, fingerprint: str, wav_path: Path) -> Path:
        from comedienne.ingest import assert_wav_has_samples

        assert_wav_has_samples(wav_path, context="cache store")
        dest = self.normalized_audio_path(fingerprint)
        if not self.enabled:
            return wav_path
        self._audio_dir.mkdir(parents=True, exist_ok=True)
        if wav_path.resolve() != dest.resolve():
            shutil.copy2(wav_path, dest)
        return dest

    def get_window_result(self, key: str) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        p = self._windows_dir / f"{key}.json"
        if not p.is_file():
            return None
        data = json.loads(p.read_text())
        if data.get("schema") != CACHE_SCHEMA:
            return None
        return data.get("result")

    def set_window_result(self, key: str, result: dict[str, Any]) -> None:
        if not self.enabled:
            return
        self._windows_dir.mkdir(parents=True, exist_ok=True)
        payload = {"schema": CACHE_SCHEMA, "result": result}
        (self._windows_dir / f"{key}.json").write_text(json.dumps(payload, sort_keys=True))