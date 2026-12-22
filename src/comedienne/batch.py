"""Batch analysis over playlists or URL list files (JSONL + resume)."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from comedienne.analyze import analyze_source
from comedienne.cache import AnalysisCache, default_cache_dir
from comedienne.config import AnalyzeParams

ProgressFn = Callable[[str], None]


def _is_url(text: str) -> bool:
    t = text.strip()
    if t.startswith("http://") or t.startswith("https://"):
        return True
    return bool(urlparse(t).scheme and urlparse(t).netloc)


def parse_batch_input_file(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    for line in lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        out.append(s)
    return out


def expand_playlist_or_channel(url: str) -> list[str]:
    cmd = [
        "yt-dlp",
        "--flat-playlist",
        "--dump-single-json",
        url,
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    data = json.loads(proc.stdout)
    entries = data.get("entries") or []
    urls: list[str] = []
    for ent in entries:
        if not ent:
            continue
        u = ent.get("url") or ent.get("webpage_url") or ent.get("id")
        if u and str(u).startswith("http"):
            urls.append(str(u))
        elif ent.get("id"):
            urls.append(f"https://www.youtube.com/watch?v={ent['id']}")
    if not urls and data.get("webpage_url"):
        urls.append(str(data["webpage_url"]))
    return urls


def resolve_batch_sources(batch_input: str) -> list[str]:
    """Playlist/channel URL or path to a text file of sources."""
    if _is_url(batch_input) and (
        "list=" in batch_input
        or "/channel/" in batch_input
        or "/@" in batch_input
        or "/c/" in batch_input
    ):
        try:
            return expand_playlist_or_channel(batch_input)
        except (subprocess.CalledProcessError, json.JSONDecodeError, FileNotFoundError):
            return [batch_input]
    p = Path(batch_input)
    if p.is_file():
        return parse_batch_input_file(p)
    return [batch_input]


def load_completed_sources(output_path: Path) -> set[str]:
    done: set[str] = set()
    if not output_path.exists():
        return done
    for line in output_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            src = row.get("source") or row.get("url")
            ok_row = row.get("ok") is True
            okish = row.get("ok") is not False and "error" not in row
            if src and (okish or ok_row):
                done.add(str(src))
        except json.JSONDecodeError:
            continue
    return done


def iter_batch_sources(
    batch_input: str,
    *,
    resume: bool,
    output_path: Path,
) -> Iterator[str]:
    all_sources = resolve_batch_sources(batch_input)
    skip = load_completed_sources(output_path) if resume else set()
    for src in all_sources:
        if src in skip:
            continue
        yield src


def run_batch(
    batch_input: str,
    *,
    output_path: Path,
    params: AnalyzeParams,
    model: str,
    backend: str,
    ollama_host: str,
    cache: AnalysisCache,
    resume: bool = False,
    fail_fast: bool = False,
    cookies_from_browser: str | None = None,
    cookies_file: str | None = None,
    progress: ProgressFn | None = None,
    output_format: str = "json",
) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sources = list(
        iter_batch_sources(batch_input, resume=resume, output_path=output_path)
    )
    ok_count = 0
    err_count = 0
    skipped = len(resolve_batch_sources(batch_input)) - len(sources) if resume else 0

    mode = "a" if output_path.exists() and resume else "w"

    with output_path.open(mode, encoding="utf-8") as out_f:
        for idx, src in enumerate(sources, start=1):
            if progress:
                progress(f"[{idx}/{len(sources)}] {src[:80]}")
            try:
                doc = analyze_source(
                    src,
                    model=model,
                    backend=backend,
                    ollama_host=ollama_host,
                    params=params,
                    cache=cache,
                    cookies_from_browser=cookies_from_browser,
                    cookies_file=cookies_file,
                    progress=progress,
                    keep_raw_cache=cache.keep_raw_cache,
                    keep_audio_cache=cache.keep_audio_cache,
                )
                row: dict[str, Any] = {
                    "source": src,
                    "ok": True,
                    "result": doc,
                }
                ok_count += 1
            except Exception as e:
                row = {"source": src, "ok": False, "error": str(e)}
                err_count += 1
                if fail_fast:
                    out_f.write(json.dumps(row) + "\n")
                    raise
            out_f.write(json.dumps(row) + "\n")
            out_f.flush()

    return {
        "output": str(output_path.resolve()),
        "processed": ok_count + err_count,
        "ok": ok_count,
        "errors": err_count,
        "skipped_resume": skipped,
        "export_note": "Each JSONL line contains full result document in 'result' when ok=True",
        "format": output_format,
    }


def default_batch_cache(cache_dir: Path | None = None) -> AnalysisCache:
    return AnalysisCache(
        cache_dir or default_cache_dir(),
        enabled=True,
        keep_raw_cache=False,
        keep_audio_cache=False,
    )