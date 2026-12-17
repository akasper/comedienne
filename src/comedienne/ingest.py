"""Download or load media; normalize to 16 kHz mono WAV via ffmpeg."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import wave
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

LOCAL_MEDIA_SUFFIXES = {".wav", ".mp3", ".m4a", ".mp4", ".webm", ".mkv", ".ogg", ".flac"}


@dataclass
class VideoInfo:
    url: str
    id: str
    title: str
    uploader: str
    duration_sec: float
    extractor: str
    source_path: Path | None = None


def is_local_media(path_str: str) -> bool:
    p = Path(path_str)
    return p.exists() and p.suffix.lower() in LOCAL_MEDIA_SUFFIXES


def _run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        check=True,
        capture_output=True,
        text=True,
        **kwargs,
    )


def normalize_audio(
    input_path: Path,
    output_path: Path,
    *,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
    ]
    if start_sec is not None:
        cmd.extend(["-ss", str(start_sec)])
    cmd.extend(["-i", str(input_path)])
    if end_sec is not None and start_sec is not None:
        cmd.extend(["-t", str(end_sec - start_sec)])
    elif end_sec is not None:
        cmd.extend(["-t", str(end_sec)])
    cmd.extend(
        [
            "-ac",
            "1",
            "-ar",
            "16000",
            "-sample_fmt",
            "s16",
            str(output_path),
        ]
    )
    _run(cmd)


class EmptyAudioError(RuntimeError):
    """Raised when normalization produces no PCM samples."""


def wav_frame_count(path: Path) -> int:
    """Return the number of PCM frames in a WAV file, or 0 if unreadable."""
    try:
        with wave.open(str(path), "rb") as wf:
            return wf.getnframes()
    except (wave.Error, OSError):
        return 0


def assert_wav_has_samples(path: Path, *, context: str = "audio") -> None:
    if not path.is_file():
        raise EmptyAudioError(f"{context}: file missing ({path})")
    n = wav_frame_count(path)
    if n <= 0:
        raise EmptyAudioError(
            f"{context}: normalized WAV has no audio samples ({path}, {path.stat().st_size} bytes)"
        )


def _duration_from_ffprobe(path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(path),
    ]
    try:
        out = _run(cmd).stdout
        data = json.loads(out)
        return float(data["format"]["duration"])
    except (subprocess.CalledProcessError, KeyError, ValueError, json.JSONDecodeError):
        return 0.0


def ingest_url(
    url: str,
    work_dir: Path,
    *,
    cookies_from_browser: str | None = None,
    cookies_file: str | None = None,
) -> tuple[Path, VideoInfo]:
    work_dir.mkdir(parents=True, exist_ok=True)
    out_tmpl = str(work_dir / "%(id)s.%(ext)s")
    cmd = [
        "yt-dlp",
        "-f",
        "bestaudio/best",
        "-o",
        out_tmpl,
        "--print",
        "after_move:filepath",
        "--print",
        "filename",
        "--no-progress",
        "--write-info-json",
    ]
    if cookies_from_browser:
        cmd.extend(["--cookies-from-browser", cookies_from_browser])
    if cookies_file:
        cmd.extend(["--cookies", cookies_file])
    cmd.append(url)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"yt-dlp failed: {proc.stderr or proc.stdout}")
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    # yt-dlp prints filepath then metadata lines; find audio file
    audio_path: Path | None = None
    for ln in reversed(lines):
        p = Path(ln)
        if p.suffix.lower() in {".wav", ".m4a", ".webm", ".opus", ".mp3"} and p.is_file():
            audio_path = p
            break
    if audio_path is None:
        candidates = list(work_dir.glob("*"))
        audio_candidates = [c for c in candidates if c.suffix.lower() in LOCAL_MEDIA_SUFFIXES]
        if not audio_candidates:
            raise RuntimeError("yt-dlp did not produce an audio file")
        audio_path = audio_candidates[0]

    info_json = audio_path.with_suffix(".info.json")
    if not info_json.is_file():
        info_json = work_dir / f"{audio_path.stem}.info.json"
    meta: dict = {}
    if info_json.is_file():
        meta = json.loads(info_json.read_text())

    vid = str(meta.get("id") or audio_path.stem)
    info = VideoInfo(
        url=meta.get("webpage_url") or meta.get("original_url") or url,
        id=vid,
        title=str(meta.get("title") or vid),
        uploader=str(meta.get("uploader") or meta.get("channel") or ""),
        duration_sec=float(meta.get("duration") or _duration_from_ffprobe(audio_path)),
        extractor=str(meta.get("extractor") or "generic"),
        source_path=audio_path,
    )
    return audio_path, info


def ingest_local(path_str: str) -> tuple[Path, VideoInfo]:
    path = Path(path_str).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    stem = path.stem
    duration = _duration_from_ffprobe(path)
    info = VideoInfo(
        url=path.as_uri(),
        id=stem,
        title=stem,
        uploader="",
        duration_sec=duration,
        extractor="local",
        source_path=path,
    )
    return path, info


def prepare_normalized_wav(
    source: str,
    cache,
    *,
    cookies_from_browser: str | None = None,
    cookies_file: str | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> tuple[Path, VideoInfo, str]:
    """Return (normalized_wav_path, video_info, fingerprint)."""
    from comedienne.cache import AnalysisCache, source_fingerprint, url_download_fingerprint

    assert isinstance(cache, AnalysisCache)
    work = Path(tempfile.mkdtemp(prefix="comedienne-dl-"))
    try:
        if is_local_media(source):
            raw_path, info = ingest_local(source)
            fp = source_fingerprint(source, raw_path, start_sec=start_sec, end_sec=end_sec)
        else:
            dl_fp = url_download_fingerprint(source)
            persist_raw = cache.enabled and cache.keep_raw_cache
            cached_raw = cache.find_raw_audio(dl_fp) if persist_raw else None
            if cached_raw is not None:
                raw_path = cached_raw
                meta = cache.load_raw_metadata(dl_fp) or {}
                info = VideoInfo(
                    url=str(meta.get("url") or source),
                    id=str(meta.get("id") or cached_raw.stem),
                    title=str(meta.get("title") or cached_raw.stem),
                    uploader=str(meta.get("uploader") or ""),
                    duration_sec=float(
                        meta.get("duration_sec") or _duration_from_ffprobe(cached_raw)
                    ),
                    extractor=str(meta.get("extractor") or "generic"),
                    source_path=cached_raw,
                )
            else:
                raw_path, info = ingest_url(
                    source,
                    work,
                    cookies_from_browser=cookies_from_browser,
                    cookies_file=cookies_file,
                )
                if persist_raw:
                    cache.store_raw_audio(
                        dl_fp,
                        raw_path,
                        {
                            "url": info.url,
                            "id": info.id,
                            "title": info.title,
                            "uploader": info.uploader,
                            "duration_sec": info.duration_sec,
                            "extractor": info.extractor,
                        },
                    )
            fp = source_fingerprint(source, None, start_sec=start_sec, end_sec=end_sec)

        if cache.has_normalized(fp):
            cached = cache.normalized_audio_path(fp)
            meta = cache.load_metadata(fp)
            if meta:
                info = VideoInfo(**{**info.__dict__, **meta})
            return cached, info, fp

        norm_tmp = work / "normalized.wav"
        normalize_audio(raw_path, norm_tmp, start_sec=start_sec, end_sec=end_sec)
        assert_wav_has_samples(norm_tmp, context="normalize_audio")
        if info.duration_sec <= 0:
            probed = _duration_from_ffprobe(norm_tmp)
            if probed > 0:
                info.duration_sec = probed
        stored = cache.store_normalized(fp, norm_tmp)
        cache.save_metadata(
            fp,
            {
                "url": info.url,
                "id": info.id,
                "title": info.title,
                "uploader": info.uploader,
                "duration_sec": info.duration_sec,
                "extractor": info.extractor,
            },
        )
        return stored, info, fp
    finally:
        with suppress(OSError):
            shutil.rmtree(work)


def check_yt_dlp() -> tuple[bool, str]:
    exe = shutil.which("yt-dlp")
    if not exe:
        return False, "yt-dlp not found in PATH"
    try:
        out = _run([exe, "--version"]).stdout.strip()
        return True, out
    except subprocess.CalledProcessError as e:
        return False, e.stderr or str(e)


def check_ffmpeg() -> tuple[bool, str]:
    for name in ("ffmpeg", "ffprobe"):
        if not shutil.which(name):
            return False, f"{name} not found in PATH"
    try:
        v = _run(["ffmpeg", "-version"]).stdout.splitlines()[0]
        return True, v
    except subprocess.CalledProcessError as e:
        return False, e.stderr or str(e)