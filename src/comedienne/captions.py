"""Subtitle fetch (yt-dlp) and VTT/SRT parsing; preceding_text for events."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from comedienne.ingest import is_local_media


@dataclass
class CaptionSegment:
    start_sec: float
    end_sec: float
    text: str


@dataclass
class CaptionTrack:
    segments: list[CaptionSegment] = field(default_factory=list)
    source: str = ""
    language: str | None = None


def _run_ytdlp(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=True, capture_output=True, text=True)


def _vtt_timestamp_to_sec(ts: str) -> float:
    ts = ts.strip()
    if ts.endswith("Z"):
        ts = ts[:-1]
    parts = ts.split(":")
    if len(parts) == 3:
        h, m, s = parts
        return int(h) * 3600 + int(m) * 60 + float(s.replace(",", "."))
    if len(parts) == 2:
        m, s = parts
        return int(m) * 60 + float(s.replace(",", "."))
    return float(ts.replace(",", "."))


_TIMESTAMP_RE = re.compile(
    r"(\d{1,2}:)?\d{1,2}:\d{2}[.,]\d{3}\s*-->\s*(\d{1,2}:)?\d{1,2}:\d{2}[.,]\d{3}"
)


def _clean_caption_line(line: str) -> str:
    line = re.sub(r"<[^>]+>", "", line)
    line = line.replace("&nbsp;", " ").replace("&amp;", "&")
    return " ".join(line.split())


def parse_vtt(text: str) -> list[CaptionSegment]:
    segments: list[CaptionSegment] = []
    lines = text.replace("\r\n", "\n").split("\n")
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        m = _TIMESTAMP_RE.search(line)
        if m:
            start_s, end_s = [p.strip() for p in line.split("-->")]
            i += 1
            text_lines: list[str] = []
            while i < len(lines) and lines[i].strip() and not _TIMESTAMP_RE.search(lines[i]):
                if not lines[i].strip().startswith("NOTE"):
                    text_lines.append(_clean_caption_line(lines[i]))
                i += 1
            body = " ".join(text_lines).strip()
            if body:
                segments.append(
                    CaptionSegment(
                        _vtt_timestamp_to_sec(start_s),
                        _vtt_timestamp_to_sec(end_s),
                        body,
                    )
                )
            continue
        i += 1
    return segments


def parse_srt(text: str) -> list[CaptionSegment]:
    normalized = text.replace("\r\n", "\n")
    blocks = re.split(r"\n\s*\n", normalized)
    pseudo_vtt_lines: list[str] = []
    for block in blocks:
        rows = [r.strip() for r in block.split("\n") if r.strip()]
        if len(rows) < 2:
            continue
        time_row = None
        time_idx = -1
        for j, r in enumerate(rows):
            if "-->" in r:
                time_row = r.replace(",", ".")
                time_idx = j
                break
        if not time_row:
            continue
        text_parts = rows[time_idx + 1 :]
        pseudo_vtt_lines.append(time_row)
        pseudo_vtt_lines.extend(text_parts)
        pseudo_vtt_lines.append("")
    return parse_vtt("\n".join(pseudo_vtt_lines))


def load_captions_file(path: Path | str) -> CaptionTrack:
    p = Path(path)
    raw = p.read_text(encoding="utf-8", errors="replace")
    suffix = p.suffix.lower()
    if suffix == ".vtt":
        segs = parse_vtt(raw)
    elif suffix == ".srt":
        segs = parse_srt(raw)
    else:
        raise ValueError(f"Unsupported caption file type: {suffix} (use .vtt or .srt)")
    return CaptionTrack(segments=segs, source=str(p.resolve()))


def fetch_captions_from_url(
    url: str,
    *,
    cookies_from_browser: str | None = None,
    cookies_file: str | None = None,
) -> tuple[CaptionTrack | None, dict[str, Any]]:
    """Download auto/manual subs via yt-dlp; returns (track, status dict)."""
    if is_local_media(url):
        return None, {"captions": "skipped_local_media"}

    status: dict[str, Any] = {"captions": "unavailable"}
    tmp = tempfile.mkdtemp(prefix="comedienne-subs-")
    out_tpl = str(Path(tmp) / "subs")
    cmd = [
        "yt-dlp",
        "--skip-download",
        "--write-subs",
        "--write-auto-subs",
        "--sub-format",
        "vtt",
        "--sub-langs",
        "en.*,en",
        "-o",
        out_tpl,
        url,
    ]
    if cookies_from_browser:
        cmd.extend(["--cookies-from-browser", cookies_from_browser])
    if cookies_file:
        cmd.extend(["--cookies", cookies_file])

    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        status["captions"] = "yt_dlp_failed"
        status["captions_detail"] = (e.stderr or e.stdout or str(e))[:500]
        shutil.rmtree(tmp, ignore_errors=True)
        return None, status
    except FileNotFoundError:
        status["captions"] = "yt_dlp_missing"
        shutil.rmtree(tmp, ignore_errors=True)
        return None, status

    vtt_files = sorted(Path(tmp).glob("*.vtt"))
    if not vtt_files:
        status["captions"] = "no_subtitles_found"
        shutil.rmtree(tmp, ignore_errors=True)
        return None, status

    chosen = vtt_files[0]
    try:
        track = load_captions_file(chosen)
        track.source = f"yt-dlp:{url}"
        status["captions"] = "ok"
        status["captions_file"] = str(chosen.name)
        # Segments copied; temp dir removed
        segments = track.segments
        out_track = CaptionTrack(segments=segments, source=track.source)
        shutil.rmtree(tmp, ignore_errors=True)
        return out_track, status
    except Exception as e:
        status["captions"] = "parse_failed"
        status["captions_detail"] = str(e)[:300]
        shutil.rmtree(tmp, ignore_errors=True)
        return None, status


def preceding_text_for_time(
    segments: list[CaptionSegment],
    event_start: float,
    window_sec: float,
) -> str | None:
    """Deduplicated transcript text in [max(0, start-window), start)."""
    lo = max(0.0, event_start - window_sec)
    pieces: list[str] = []
    seen: set[str] = set()
    for seg in segments:
        if seg.end_sec <= lo or seg.start_sec >= event_start:
            continue
        t = seg.text.strip()
        if not t or t in seen:
            continue
        seen.add(t)
        pieces.append(t)
    if not pieces:
        return None
    return " ".join(pieces)


def attach_preceding_text(
    events: list[dict[str, Any]],
    track: CaptionTrack | None,
    *,
    caption_window: float,
) -> None:
    if track is None or not track.segments:
        for ev in events:
            ev.setdefault("preceding_text", None)
        return
    for ev in events:
        ev["preceding_text"] = preceding_text_for_time(
            track.segments,
            float(ev["start_sec"]),
            caption_window,
        )