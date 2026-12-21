"""YouTube / yt-dlp chapter metadata (no audio download)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from comedienne.ingest import VideoInfo, _duration_from_ffprobe, is_local_media
from comedienne.segments import TimeSegment, intersect_segments_with_bounds, merge_time_segments


@dataclass(frozen=True)
class Chapter:
    title: str
    start_sec: float
    end_sec: float


class ChapterSelectionError(RuntimeError):
    """Raised when --chapter patterns match nothing."""


def _run_ytdlp_dump_json(
    source: str,
    *,
    cookies_from_browser: str | None = None,
    cookies_file: str | None = None,
) -> dict:
    exe = shutil.which("yt-dlp")
    if not exe:
        raise RuntimeError("yt-dlp not found in PATH (required for chapter metadata)")
    cmd = [
        exe,
        "--dump-single-json",
        "--skip-download",
        "--no-playlist",
        "--no-warnings",
    ]
    if cookies_from_browser:
        cmd.extend(["--cookies-from-browser", cookies_from_browser])
    if cookies_file:
        cmd.extend(["--cookies", cookies_file])
    cmd.append(source)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"yt-dlp metadata failed: {proc.stderr or proc.stdout}")
    return json.loads(proc.stdout)


def chapters_from_info(meta: dict, *, duration_sec: float) -> list[Chapter]:
    raw = meta.get("chapters") or []
    chapters: list[Chapter] = []
    for i, ch in enumerate(raw):
        if not isinstance(ch, dict):
            continue
        start = float(ch.get("start_time") or ch.get("start") or 0.0)
        title = str(ch.get("title") or f"Chapter {i + 1}")
        if i + 1 < len(raw):
            nxt = raw[i + 1]
            end = float(nxt.get("start_time") or nxt.get("start") or duration_sec)
        else:
            end = duration_sec if duration_sec > 0 else start + 60.0
        if end > start:
            chapters.append(Chapter(title=title, start_sec=start, end_sec=end))
    return chapters


def fetch_media_info(
    source: str,
    *,
    cookies_from_browser: str | None = None,
    cookies_file: str | None = None,
) -> tuple[VideoInfo, list[Chapter]]:
    """Return video metadata and chapters without downloading audio."""
    if is_local_media(source):
        meta = _run_ytdlp_dump_json(
            source,
            cookies_from_browser=cookies_from_browser,
            cookies_file=cookies_file,
        )
    else:
        meta = _run_ytdlp_dump_json(
            source,
            cookies_from_browser=cookies_from_browser,
            cookies_file=cookies_file,
        )
    path = Path(source) if is_local_media(source) else None
    duration = float(meta.get("duration") or 0.0)
    if duration <= 0 and path is not None:
        duration = _duration_from_ffprobe(path)
    vid = str(meta.get("id") or (path.stem if path else "unknown"))
    info = VideoInfo(
        url=str(meta.get("webpage_url") or meta.get("original_url") or source),
        id=vid,
        title=str(meta.get("title") or vid),
        uploader=str(meta.get("uploader") or meta.get("channel") or ""),
        duration_sec=duration,
        extractor=str(meta.get("extractor") or ("local" if path else "generic")),
        source_path=path,
    )
    chapters = chapters_from_info(meta, duration_sec=duration)
    return info, chapters


def pattern_matches(title: str, pattern: str) -> bool:
    """Case-insensitive substring match by default; try regex when pattern contains meta chars."""
    if re.search(r"[\\^$.|?*+()[{]", pattern):
        try:
            return re.search(pattern, title, flags=re.IGNORECASE) is not None
        except re.error:
            pass
    return pattern.casefold() in title.casefold()


def filter_chapters(
    chapters: list[Chapter],
    *,
    include_patterns: list[str],
    exclude_patterns: list[str],
) -> list[Chapter]:
    selected = chapters
    if include_patterns:
        selected = [
            ch
            for ch in chapters
            if any(pattern_matches(ch.title, pat) for pat in include_patterns)
        ]
    if exclude_patterns:
        selected = [
            ch
            for ch in selected
            if not any(pattern_matches(ch.title, pat) for pat in exclude_patterns)
        ]
    return selected


def chapters_to_segments(chapters: list[Chapter]) -> list[TimeSegment]:
    return [
        TimeSegment(ch.start_sec, ch.end_sec, ch.title)
        for ch in chapters
        if ch.end_sec > ch.start_sec
    ]


def resolve_chapter_segments(
    source: str,
    *,
    include_patterns: list[str],
    exclude_patterns: list[str],
    bounds_start: float | None,
    bounds_end: float | None,
    cookies_from_browser: str | None = None,
    cookies_file: str | None = None,
) -> tuple[VideoInfo, list[Chapter], list[TimeSegment], dict]:
    """
    Select chapter time ranges intersected with optional start/end bounds.

    Returns (info, all_chapters, selected_segments, notes).
    """
    info, all_chapters = fetch_media_info(
        source,
        cookies_from_browser=cookies_from_browser,
        cookies_file=cookies_file,
    )
    notes: dict = {"chapter_count": len(all_chapters)}
    if include_patterns and not all_chapters:
        raise ChapterSelectionError(
            "No chapters found in this video; --chapter cannot select anything."
        )

    filtered = filter_chapters(
        all_chapters,
        include_patterns=include_patterns,
        exclude_patterns=exclude_patterns,
    )
    if include_patterns and not filtered:
        titles = ", ".join(ch.title for ch in all_chapters[:12])
        extra = "…" if len(all_chapters) > 12 else ""
        raise ChapterSelectionError(
            f"No chapters matched --chapter pattern(s); "
            f"found {len(all_chapters)} chapter(s): {titles}{extra}"
        )

    if exclude_patterns and not all_chapters:
        notes["skip_chapter_no_metadata"] = True
        segments: list[TimeSegment] = []
    else:
        segments = chapters_to_segments(filtered)

    if segments:
        segments = intersect_segments_with_bounds(
            segments, start_sec=bounds_start, end_sec=bounds_end
        )

    if include_patterns and not segments:
        raise ChapterSelectionError(
            "Chapter pattern(s) matched, but no selected chapter overlaps the analysis "
            "window (--start / --end)."
        )

    notes["selected_chapter_segments"] = len(segments)
    return info, all_chapters, merge_time_segments(segments, gap_sec=0.0), notes


def build_chapters_document(
    info: VideoInfo,
    chapters: list[Chapter],
    *,
    source: str,
) -> dict:
    return {
        "schema_version": "1.0",
        "source": source,
        "video": {
            "url": info.url,
            "id": info.id,
            "title": info.title,
            "uploader": info.uploader,
            "duration_sec": round(info.duration_sec, 2),
            "extractor": info.extractor,
        },
        "chapters": [
            {
                "title": ch.title,
                "start_sec": round(ch.start_sec, 2),
                "end_sec": round(ch.end_sec, 2),
                "duration_sec": round(ch.end_sec - ch.start_sec, 2),
            }
            for ch in chapters
        ],
    }