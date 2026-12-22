"""Export analysis documents to json, csv, srt, vtt, edl, markdown, chapters."""

from __future__ import annotations

import csv
import io
import json
import re
from typing import Any, Literal

OutputFormat = Literal[
    "json",
    "csv",
    "srt",
    "vtt",
    "edl",
    "markdown",
    "chapters",
]


def parse_output_format(raw: str) -> OutputFormat:
    key = raw.strip().lower()
    allowed: tuple[OutputFormat, ...] = (
        "json",
        "csv",
        "srt",
        "vtt",
        "edl",
        "markdown",
        "chapters",
    )
    if key not in allowed:
        raise ValueError(
            f"Unknown format {raw!r}. Use: {', '.join(allowed)}"
        )
    return key  # type: ignore[return-value]


def _format_vtt_time(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")


def _format_srt_time(sec: float) -> str:
    return _format_vtt_time(sec)


def _youtube_watch_url(video: dict[str, Any], t_sec: float) -> str | None:
    url = video.get("url") or ""
    if "youtube.com" in url or "youtu.be" in url:
        vid = video.get("id") or ""
        if vid:
            return f"https://www.youtube.com/watch?v={vid}&t={int(t_sec)}"
        base = url.split("&")[0]
        sep = "&" if "?" in base else "?"
        return f"{base}{sep}t={int(t_sec)}"
    return None


def _format_chapter_time(sec: float) -> str:
    s = int(sec)
    h, rem = divmod(s, 3600)
    m, ss = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{ss:02d}"
    return f"{m}:{ss:02d}"


def export_document(doc: dict[str, Any], fmt: OutputFormat) -> str:
    events = doc.get("events") or []
    video = doc.get("video") or {}

    if fmt == "json":
        return json.dumps(doc, indent=2, sort_keys=False)

    if fmt == "csv":
        buf = io.StringIO()
        fields = [
            "type",
            "start_sec",
            "end_sec",
            "duration_sec",
            "intensity",
            "confidence",
            "relative_db",
            "preceding_text",
            "notes",
        ]
        w = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for ev in events:
            row = {k: ev.get(k, "") for k in fields}
            w.writerow(row)
        return buf.getvalue()

    if fmt == "srt":
        lines: list[str] = []
        for i, ev in enumerate(events, start=1):
            lines.append(str(i))
            lines.append(
                f"{_format_srt_time(ev['start_sec'])} --> {_format_srt_time(ev['end_sec'])}"
            )
            label = f"[{ev['type']}] intensity={ev.get('intensity', 0):.2f}"
            prev = ev.get("preceding_text")
            if prev:
                label = f"{label} — {prev[:200]}"
            lines.append(label)
            lines.append("")
        return "\n".join(lines)

    if fmt == "vtt":
        lines = ["WEBVTT", ""]
        for ev in events:
            lines.append(
                f"{_format_vtt_time(ev['start_sec'])} --> {_format_vtt_time(ev['end_sec'])}"
            )
            label = f"[{ev['type']}] intensity={ev.get('intensity', 0):.2f}"
            prev = ev.get("preceding_text")
            if prev:
                label = f"{label} — {prev[:200]}"
            lines.append(label)
            lines.append("")
        return "\n".join(lines)

    if fmt == "edl":
        # CMX 3600 style: 001  V     C        00:00:00:00 00:00:00:00 00:00:00:00 00:00:00:00
        def _edl_tc(sec: float) -> str:
            frames = int(sec * 30)
            f = frames % 30
            s_total = frames // 30
            s = s_total % 60
            m = (s_total // 60) % 60
            h = s_total // 3600
            return f"{h:02d}:{m:02d}:{s:02d}:{f:02d}"

        title = (video.get("title") or "Comedienne")[:32]
        title = re.sub(r"[^\w\s-]", "", title)
        lines = [f"TITLE: {title}", "FCM: NON-DROP FRAME", ""]
        for i, ev in enumerate(events, start=1):
            name = f"{ev['type']}_{int(ev['start_sec'])}"
            tc = _edl_tc(ev["start_sec"])
            meta = f"|C:ResolveColor |M:{ev['type']} |D:{ev.get('intensity', 0):.2f}"
            lines.append(
                f"{i:03d}  {name[:16]:<16} V     C        {tc} {tc} {tc} {tc}  {meta}"
            )
        return "\n".join(lines) + "\n"

    if fmt == "markdown":
        title = video.get("title") or "Analysis"
        lines = [f"# Highlights — {title}", ""]
        ranked = sorted(events, key=lambda e: (-float(e.get("intensity", 0)), e["start_sec"]))
        for ev in ranked:
            t = _format_chapter_time(ev["start_sec"])
            link = _youtube_watch_url(video, ev["start_sec"])
            head = f"**{ev['type']}** @ {t} (intensity {ev.get('intensity', 0):.2f})"
            if link:
                head = f"{head} — [open]({link})"
            lines.append(f"- {head}")
            prev = ev.get("preceding_text")
            if prev:
                snippet = prev if len(prev) <= 280 else prev[:277] + "..."
                lines.append(f"  > {snippet}")
        return "\n".join(lines) + "\n"

    if fmt == "chapters":
        by_start = sorted(events, key=lambda e: e["start_sec"])
        lines: list[str] = []
        for ev in by_start:
            t = _format_chapter_time(ev["start_sec"])
            lines.append(f"{t} {ev['type']} (intensity {ev.get('intensity', 0):.2f})")
        return "\n".join(lines) + ("\n" if lines else "")

    raise ValueError(f"Unhandled format: {fmt}")