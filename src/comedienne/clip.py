"""Top-N highlight clipping via ffmpeg."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from comedienne.ingest import is_local_media, normalize_audio

ProgressFn = Callable[[str], None]


def _run_ffmpeg_cut(
    input_path: Path,
    output_path: Path,
    *,
    start_sec: float,
    duration_sec: float,
    audio_only: bool,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        str(max(0.0, start_sec)),
        "-i",
        str(input_path),
        "-t",
        str(max(0.1, duration_sec)),
    ]
    if audio_only:
        cmd.extend(["-vn", "-ac", "1", "-ar", "16000"])
    cmd.append(str(output_path))
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def select_top_events(
    doc: dict[str, Any],
    *,
    top: int = 5,
    event_type: str | None = None,
    min_intensity: float = 0.0,
) -> list[dict[str, Any]]:
    events = list(doc.get("events") or [])
    if event_type:
        events = [e for e in events if e.get("type") == event_type]
    events = [e for e in events if float(e.get("intensity", 0)) >= min_intensity]
    events.sort(key=lambda e: (-float(e.get("intensity", 0)), e["start_sec"]))
    return events[: max(0, top)]


def cut_clips(
    source: str,
    doc: dict[str, Any],
    *,
    out_dir: Path,
    top: int = 5,
    event_type: str | None = None,
    min_intensity: float = 0.0,
    lead_sec: float = 15.0,
    tail_sec: float = 5.0,
    audio_only: bool = False,
    progress: ProgressFn | None = None,
) -> dict[str, Any]:
    """Cut top events from *source*; *doc* must include video duration when possible."""
    from comedienne.cache import AnalysisCache
    from comedienne.ingest import prepare_normalized_wav

    selected = select_top_events(
        doc,
        top=top,
        event_type=event_type,
        min_intensity=min_intensity,
    )
    if not selected:
        return {"clips": [], "source": source, "out_dir": str(out_dir)}

    cache = AnalysisCache(None, enabled=False, keep_raw_cache=False, keep_audio_cache=False)
    media_path: Path
    full_duration = float((doc.get("video") or {}).get("duration_sec") or 0)

    if is_local_media(source):
        media_path = Path(source).resolve()
    else:
        # For URLs, use cached raw if analyze ran; else require local path in doc
        wav_path, info, _fp = prepare_normalized_wav(source, cache)
        media_path = info.source_path or Path(source)
        if not media_path.exists():
            media_path = Path(wav_path)
        full_duration = info.duration_sec or full_duration
        if progress:
            progress(f"Using media at {media_path}")

    clips: list[dict[str, Any]] = []
    ext = "wav" if audio_only else "mp4"

    for rank, ev in enumerate(selected, start=1):
        anchor = float(ev["start_sec"])
        clip_start = max(0.0, anchor - lead_sec)
        if full_duration > 0:
            clip_start = min(clip_start, max(0.0, full_duration - 0.1))
        clip_end = anchor + tail_sec
        if full_duration > 0:
            clip_end = min(clip_end, full_duration)
        duration = max(0.1, clip_end - clip_start)
        fname = f"{rank:02d}_{ev['type']}_{int(anchor)}s.{ext}"
        out_path = out_dir / fname

        if audio_only and media_path.suffix.lower() != ".wav":
            tmp_wav = out_dir / f".tmp_{fname}.wav"
            try:
                clip_end = clip_start + duration
                normalize_audio(media_path, tmp_wav, start_sec=clip_start, end_sec=clip_end)
                out_path = out_dir / fname
                if tmp_wav.exists():
                    tmp_wav.rename(out_path)
            except Exception:
                _run_ffmpeg_cut(
                    media_path,
                    out_path,
                    start_sec=clip_start,
                    duration_sec=duration,
                    audio_only=True,
                )
        else:
            _run_ffmpeg_cut(
                media_path,
                out_path,
                start_sec=clip_start,
                duration_sec=duration,
                audio_only=audio_only,
            )

        clips.append(
            {
                "rank": rank,
                "path": str(out_path),
                "event_type": ev["type"],
                "event_start_sec": ev["start_sec"],
                "clip_start_sec": round(clip_start, 2),
                "clip_end_sec": round(clip_start + duration, 2),
                "intensity": ev.get("intensity"),
            }
        )
        if progress:
            progress(f"Wrote {out_path}")

    return {
        "source": source,
        "out_dir": str(out_dir.resolve()),
        "clips": clips,
    }


def manifest_json(manifest: dict[str, Any]) -> str:
    return json.dumps(manifest, indent=2)