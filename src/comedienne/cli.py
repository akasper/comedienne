"""Typer CLI for comedienne."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from comedienne import __version__
from comedienne.analyze import analyze_source
from comedienne.benchmark import format_benchmark_table, run_benchmark
from comedienne.cache import AnalysisCache, default_cache_dir
from comedienne.chapters import build_chapters_document, fetch_media_info
from comedienne.config import AnalyzeParams, default_model, default_ollama_host
from comedienne.ollama.client import list_installed_models
from comedienne.self_test import run_self_test

cache_app = typer.Typer(help="Inspect or clear on-disk analysis cache.", no_args_is_help=True)

app = typer.Typer(
    name="comedienne",
    help="Extract laughter/applause timestamps from video URLs via local Ollama.",
    no_args_is_help=True,
)
app.add_typer(cache_app, name="cache")
console = Console(stderr=True)


def _human_bytes(n: int) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024 or unit == "TiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024
    return f"{n:.1f} TiB"


@app.callback()
def main_version(
    version: Annotated[
        bool | None,
        typer.Option("--version", help="Show version and exit."),
    ] = None,
) -> None:
    if version:
        typer.echo(__version__)
        raise typer.Exit(0)


@app.command("analyze")
def analyze_cmd(
    url_or_path: Annotated[str, typer.Argument(help="YouTube/Vimeo URL or local media path.")],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write JSON to file instead of stdout."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", envvar="OLLAMA_MODEL", help="Ollama model name."),
    ] = None,
    backend: Annotated[
        str,
        typer.Option("--backend", envvar="COMEDIENNE_BACKEND"),
    ] = "auto",
    ollama_host: Annotated[
        str | None,
        typer.Option("--ollama-host", envvar="OLLAMA_HOST"),
    ] = None,
    window: Annotated[float, typer.Option("--window")] = 10.0,
    hop: Annotated[float, typer.Option("--hop")] = 5.0,
    min_confidence: Annotated[float, typer.Option("--min-confidence")] = 0.5,
    prefilter: Annotated[
        bool,
        typer.Option(
            "--prefilter/--no-prefilter",
            help=(
                "RMS/spectral pre-filter before Ollama (skips quiet speech windows). "
                "Off by default; useful with slow chat models."
            ),
        ),
    ] = False,
    cache_dir: Annotated[
        Path | None,
        typer.Option("--cache-dir", help="Override cache directory."),
    ] = None,
    no_cache: Annotated[bool, typer.Option("--no-cache")] = False,
    no_raw_cache: Annotated[
        bool,
        typer.Option(
            "--no-raw-cache",
            help="Do not persist yt-dlp downloads under cache/raw/ (temp files only).",
        ),
    ] = False,
    cookies_from_browser: Annotated[
        str | None,
        typer.Option("--cookies-from-browser"),
    ] = None,
    cookies: Annotated[
        Path | None,
        typer.Option("--cookies", help="Netscape cookies file for yt-dlp."),
    ] = None,
    start: Annotated[float | None, typer.Option("--start")] = None,
    end: Annotated[float | None, typer.Option("--end")] = None,
    chapter: Annotated[
        list[str],
        typer.Option(
            "--chapter",
            help="Analyze only chapters whose title contains this text (repeatable).",
        ),
    ] = None,
    skip_chapter: Annotated[
        list[str],
        typer.Option(
            "--skip-chapter",
            help="Exclude chapters whose title contains this text (repeatable).",
        ),
    ] = None,
    speaker_ref: Annotated[
        str | None,
        typer.Option(
            "--speaker-ref",
            help="WAV/MP3/M4A enrollment clip for target-speaker scanning (optional extra).",
        ),
    ] = None,
    speaker_ref_range: Annotated[
        str | None,
        typer.Option(
            "--speaker-ref-range",
            help="Enroll speaker from source timestamps (e.g. 45:00-45:30).",
        ),
    ] = None,
    speaker_threshold: Annotated[float, typer.Option("--speaker-threshold")] = 0.55,
    speaker_pad: Annotated[
        float | None,
        typer.Option(
            "--speaker-pad",
            help="Trailing pad in seconds after matched speech (default 15; leading pad 2s).",
        ),
    ] = None,
    speaker_stride: Annotated[float, typer.Option("--speaker-stride")] = 7.5,
) -> None:
    """Analyze a video or file for laughter and applause events."""
    if skip_chapter is None:
        skip_chapter = []
    if chapter is None:
        chapter = []
    pad_trailing = 15.0 if speaker_pad is None else speaker_pad
    params = AnalyzeParams(
        window_sec=window,
        hop_sec=hop,
        min_confidence=min_confidence,
        use_prefilter=prefilter,
        start_sec=start,
        end_sec=end,
        chapter_patterns=list(chapter),
        skip_chapter_patterns=list(skip_chapter),
        speaker_ref=speaker_ref,
        speaker_ref_range=speaker_ref_range,
        speaker_threshold=speaker_threshold,
        speaker_pad_trailing=pad_trailing,
        speaker_stride=speaker_stride,
    )
    cache = AnalysisCache(
        cache_dir or default_cache_dir(),
        enabled=not no_cache,
        keep_raw_cache=not no_raw_cache and not no_cache,
    )
    host = ollama_host or default_ollama_host()
    mdl = model or default_model()

    if backend not in ("auto", "systemone", "chat"):
        console.print(f"[red]Invalid backend: {backend}[/red]")
        raise typer.Exit(2)

    def progress(msg: str) -> None:
        console.print(msg)

    try:
        doc = analyze_source(
            url_or_path,
            model=mdl,
            backend=backend,  # type: ignore[arg-type]
            ollama_host=host,
            params=params,
            cache=cache,
            cookies_from_browser=cookies_from_browser,
            cookies_file=str(cookies) if cookies else None,
            progress=progress,
        )
    except Exception as e:
        console.print(f"[red]Analyze failed:[/red] {e}")
        raise typer.Exit(1) from e

    targeting = doc.get("stats", {}).get("targeting")
    if targeting:
        console.print(
            "Targeting: "
            f"analyzed {targeting.get('analyzed_duration_sec', '?')}s / "
            f"{targeting.get('full_duration_sec', '?')}s video "
            f"({targeting.get('skipped_pct', 0)}% skipped)"
        )

    text = json.dumps(doc, indent=2, sort_keys=False)
    if output:
        output.write_text(text)
        console.print(f"Wrote {output}")
    else:
        typer.echo(text)


@app.command("chapters")
def chapters_cmd(
    source: Annotated[str, typer.Argument(help="YouTube/Vimeo URL or local media path.")],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write JSON to file instead of stdout."),
    ] = None,
    cookies_from_browser: Annotated[
        str | None,
        typer.Option("--cookies-from-browser"),
    ] = None,
    cookies: Annotated[
        Path | None,
        typer.Option("--cookies", help="Netscape cookies file for yt-dlp."),
    ] = None,
) -> None:
    """List video chapters from yt-dlp metadata (no audio download)."""
    try:
        info, chapters = fetch_media_info(
            source,
            cookies_from_browser=cookies_from_browser,
            cookies_file=str(cookies) if cookies else None,
        )
    except Exception as e:
        console.print(f"[red]Chapter lookup failed:[/red] {e}")
        raise typer.Exit(1) from e
    doc = build_chapters_document(info, chapters, source=source)
    text = json.dumps(doc, indent=2, sort_keys=False)
    if output:
        output.write_text(text)
        console.print(f"Wrote {output}")
    else:
        typer.echo(text)


@cache_app.command("info")
def cache_info_cmd(
    cache_dir: Annotated[
        Path | None,
        typer.Option("--cache-dir", help="Override cache directory."),
    ] = None,
) -> None:
    """Show cache directory sizes (raw downloads, normalized audio, window results)."""
    cache = AnalysisCache(cache_dir or default_cache_dir(), enabled=True)
    info = cache.cache_info()
    table = Table(title=f"Cache at {info['root']}")
    table.add_column("Area")
    table.add_column("Files", justify="right")
    table.add_column("Size", justify="right")
    for area in ("raw", "audio", "windows"):
        row = info[area]
        table.add_row(area, str(row["files"]), _human_bytes(row["bytes"]))
    table.add_row("total", "", _human_bytes(info["total_bytes"]), style="bold")
    console.print(table)


@cache_app.command("clear")
def cache_clear_cmd(
    cache_dir: Annotated[
        Path | None,
        typer.Option("--cache-dir", help="Override cache directory."),
    ] = None,
    raw_only: Annotated[
        bool,
        typer.Option("--raw-only", help="Remove only cache/raw/ (compressed downloads)."),
    ] = False,
) -> None:
    """Delete cached audio files (all areas by default)."""
    cache = AnalysisCache(cache_dir or default_cache_dir(), enabled=True)
    removed = cache.clear_cache(raw_only=raw_only)
    scope = "raw" if raw_only else "raw, audio, and windows"
    console.print(
        f"Cleared {scope}: "
        f"{removed['raw']} raw, {removed['audio']} audio, {removed['windows']} window files."
    )


@app.command("models")
def models_cmd(
    ollama_host: Annotated[
        str | None,
        typer.Option("--ollama-host", envvar="OLLAMA_HOST"),
    ] = None,
) -> None:
    """List Ollama models; highlight known audio-capable ones."""
    try:
        models = list_installed_models()
    except Exception as e:
        console.print(f"[red]Could not reach Ollama:[/red] {e}")
        raise typer.Exit(1) from e

    table = Table(title="Ollama models")
    table.add_column("Model")
    table.add_column("Audio-capable")
    table.add_column("Size")
    for m in models:
        audio = "yes" if m.get("audio_capable") else ""
        size = str(m.get("size") or "")
        style = "bold green" if m.get("audio_capable") else ""
        table.add_row(m["name"], audio, size, style=style)
    console.print(table)


@app.command("self-test")
def self_test_cmd(
    model: Annotated[
        str | None,
        typer.Option("--model", envvar="OLLAMA_MODEL"),
    ] = None,
    ollama_host: Annotated[
        str | None,
        typer.Option("--ollama-host", envvar="OLLAMA_HOST"),
    ] = None,
) -> None:
    """Verify yt-dlp, ffmpeg, Ollama, and audio inference."""
    report = run_self_test(model=model, ollama_host=ollama_host)
    typer.echo(json.dumps(report, indent=2))
    if not report["ok"]:
        raise typer.Exit(1)


@app.command("benchmark")
def benchmark_cmd(
    manifest: Annotated[Path, typer.Argument(help="Benchmark manifest JSON path.")],
    models: Annotated[
        str | None,
        typer.Option("--models", help="Comma-separated Ollama models to test."),
    ] = None,
    ollama_host: Annotated[
        str | None,
        typer.Option("--ollama-host", envvar="OLLAMA_HOST"),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o"),
    ] = None,
    no_cache: Annotated[bool, typer.Option("--no-cache")] = False,
    window: Annotated[float, typer.Option("--window")] = 10.0,
    hop: Annotated[float, typer.Option("--hop")] = 5.0,
) -> None:
    """Run labeled benchmark manifest and report metrics."""
    model_list = [m.strip() for m in models.split(",")] if models else None
    params = AnalyzeParams(window_sec=window, hop_sec=hop)
    report = run_benchmark(
        manifest,
        models=model_list,
        ollama_host=ollama_host,
        params=params,
        no_cache=no_cache,
    )
    text = json.dumps(report, indent=2)
    if output:
        output.write_text(text)
    else:
        typer.echo(text)
    console.print(format_benchmark_table(report))


if __name__ == "__main__":
    app()