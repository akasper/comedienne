"""FastMCP stdio server exposing comedienne tools."""

from __future__ import annotations

import logging
import sys

from comedienne.analyze import analyze_source
from comedienne.batch import default_batch_cache, run_batch
from comedienne.cache import AnalysisCache, default_cache_dir
from comedienne.chapters import build_chapters_document, fetch_media_info
from comedienne.clip import cut_clips
from comedienne.config import (
    AnalyzeParams,
    apply_backend_timing_defaults,
    default_model,
    default_ollama_host,
    resolve_backend,
)
from comedienne.export import export_document, parse_output_format
from comedienne.ollama.client import list_installed_models
from comedienne.reaction_classes import ReactionConfigError, configure_event_params
from comedienne.self_test import run_doctor, run_self_test

# All logging to stderr — stdout is reserved for MCP JSON-RPC.
logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("comedienne.mcp")


def _build_mcp():
    try:
        from fastmcp import FastMCP
    except ImportError as e:
        raise SystemExit("fastmcp is required for comedienne-mcp") from e

    mcp = FastMCP("comedienne")

    @mcp.tool()
    def analyze_video(
        url: str,
        model: str | None = None,
        backend: str = "auto",
        min_confidence: float | None = None,
        min_applause_confidence: float | None = None,
        window_sec: float | None = None,
        hop_sec: float | None = None,
        use_prefilter: bool = False,
        start_sec: float | None = None,
        end_sec: float | None = None,
        ollama_host: str | None = None,
        no_raw_cache: bool = False,
        no_audio_cache: bool = False,
        chapters: list[str] | None = None,
        skip_chapters: list[str] | None = None,
        speaker_ref: str | None = None,
        speaker_ref_range: str | None = None,
        speaker_threshold: float = 0.55,
        speaker_pad_trailing: float = 15.0,
        speaker_stride: float = 7.5,
        music_gate: float = 0.35,
        device: str = "auto",
        audioset_batch_size: int = 16,
        events: str | None = None,
        preset: str | None = None,
        with_captions: bool = False,
        caption_window: float = 20.0,
        captions_file: str | None = None,
        output_format: str = "json",
    ) -> dict:
        """
        Detect audience reactions and highlight moments in stand-up, sermons, podcasts, or keynotes.

        Detect laughter/applause (and optional gasp, cheering, etc.) from URLs or local files.
        Use `speaker_ref` to limit scanning to a target speaker's segments.
        Use `with_captions` or `captions_file` for preceding transcript on each event.
        For playlists, prefer `batch_analyze` with disk-safe cache flags.
        """
        mdl = model or default_model()
        resolved = resolve_backend(backend, mdl)  # type: ignore[arg-type]
        params = AnalyzeParams(use_prefilter=use_prefilter)
        apply_backend_timing_defaults(
            params,
            resolved,
            window=window_sec,
            hop=hop_sec,
            min_confidence=min_confidence,
            min_applause_confidence=min_applause_confidence,
        )
        params.start_sec = start_sec
        params.end_sec = end_sec
        params.chapter_patterns = list(chapters or [])
        params.skip_chapter_patterns = list(skip_chapters or [])
        params.speaker_ref = speaker_ref
        params.speaker_ref_range = speaker_ref_range
        params.speaker_threshold = speaker_threshold
        params.speaker_pad_trailing = speaker_pad_trailing
        params.speaker_stride = speaker_stride
        params.music_gate = music_gate
        params.device = device  # type: ignore[assignment]
        params.audioset_batch_size = audioset_batch_size
        try:
            configure_event_params(params, events=events, preset=preset)
        except ReactionConfigError as e:
            return {"ok": False, "error": str(e)}
        params.with_captions = with_captions or bool(captions_file)
        params.caption_window = caption_window
        params.captions_file = captions_file
        try:
            fmt = parse_output_format(output_format)
        except ValueError as e:
            return {"ok": False, "error": str(e)}
        params.output_format = fmt
        cache = AnalysisCache(
            default_cache_dir(),
            enabled=True,
            keep_raw_cache=not no_raw_cache,
            keep_audio_cache=not no_audio_cache,
        )
        doc = analyze_source(
            url,
            model=mdl,
            backend=backend,
            ollama_host=ollama_host or default_ollama_host(),
            params=params,
            cache=cache,
            keep_raw_cache=not no_raw_cache,
            keep_audio_cache=not no_audio_cache,
            progress=lambda msg: logger.info(msg),
        )
        if fmt != "json":
            return {
                "document": doc,
                "formatted": export_document(doc, fmt),
                "format": fmt,
            }
        return doc

    @mcp.tool()
    def clip_highlights(
        url: str,
        top: int = 5,
        event_type: str | None = None,
        min_intensity: float = 0.0,
        lead_sec: float = 15.0,
        tail_sec: float = 5.0,
        audio_only: bool = False,
        out_dir: str = "clips",
        events: str | None = None,
        preset: str | None = None,
    ) -> dict:
        """
        Analyze a video (or reuse logic inline), then ffmpeg-cut the top-N reaction clips.

        Ideal after `analyze_video` when you want editable `.mp4` or `.wav` files for social clips
        or a timeline. Filters by reaction `event_type` and `min_intensity` when set.
        """
        from pathlib import Path

        mdl = default_model()
        params = AnalyzeParams()
        apply_backend_timing_defaults(
            params,
            "audioset",
            window=None,
            hop=None,
            min_confidence=None,
            min_applause_confidence=None,
        )
        configure_event_params(params, events=events, preset=preset)
        cache = AnalysisCache(default_cache_dir(), enabled=True)
        doc = analyze_source(
            url,
            model=mdl,
            backend="audioset",
            params=params,
            cache=cache,
            progress=lambda msg: logger.info(msg),
        )
        return cut_clips(
            url,
            doc,
            out_dir=Path(out_dir),
            top=top,
            event_type=event_type,
            min_intensity=min_intensity,
            lead_sec=lead_sec,
            tail_sec=tail_sec,
            audio_only=audio_only,
            progress=lambda msg: logger.info(msg),
        )

    @mcp.tool()
    def batch_analyze(
        batch_input: str,
        output_path: str = "results.jsonl",
        resume: bool = False,
        fail_fast: bool = False,
        events: str | None = None,
        preset: str | None = None,
        with_captions: bool = False,
        speaker_ref: str | None = None,
        device: str = "auto",
        music_gate: float = 0.35,
        audioset_batch_size: int = 16,
        no_raw_cache: bool = True,
        no_audio_cache: bool = True,
    ) -> dict:
        """
        Run analysis across a YouTube playlist/channel or a text file of URLs (JSONL output).

        Writes one JSON line per source. Use `resume=True` to skip items already present in
        `output_path`. Defaults disable raw/audio cache retention for disk-safe corpus runs.
        """
        from pathlib import Path

        mdl = default_model()
        params = AnalyzeParams()
        apply_backend_timing_defaults(
            params,
            "audioset",
            window=None,
            hop=None,
            min_confidence=None,
            min_applause_confidence=None,
        )
        configure_event_params(params, events=events, preset=preset)
        params.with_captions = with_captions
        params.speaker_ref = speaker_ref
        params.device = device  # type: ignore[assignment]
        params.music_gate = music_gate
        params.audioset_batch_size = audioset_batch_size
        cache = default_batch_cache()
        cache.keep_raw_cache = not no_raw_cache
        cache.keep_audio_cache = not no_audio_cache
        return run_batch(
            batch_input,
            output_path=Path(output_path),
            params=params,
            model=mdl,
            backend="audioset",
            ollama_host=default_ollama_host(),
            cache=cache,
            resume=resume,
            fail_fast=fail_fast,
            progress=lambda msg: logger.info(msg),
        )

    @mcp.tool()
    def list_chapters(url: str, ollama_host: str | None = None) -> dict:
        """Return yt-dlp chapter metadata for a URL or local file (no download)."""
        del ollama_host  # reserved for API symmetry
        info, chapter_list = fetch_media_info(url)
        return build_chapters_document(info, chapter_list, source=url)

    @mcp.tool()
    def list_models(ollama_host: str | None = None) -> list:
        """List installed Ollama models with audio-capability hints."""
        from comedienne.ollama.client import OllamaClient

        client = OllamaClient(ollama_host)
        return list_installed_models(client)

    @mcp.tool()
    def self_test(
        model: str | None = None,
        ollama_host: str | None = None,
        backend: str = "auto",
    ) -> dict:
        """Verify dependencies and inference for the active backend."""
        return run_self_test(model=model, ollama_host=ollama_host, backend=backend)

    @mcp.tool()
    def doctor(backend: str = "auto") -> dict:
        """Check ffmpeg/yt-dlp/AudioSet and report OS-specific install hints for missing tools."""
        return run_doctor(backend=backend)

    return mcp


def main() -> None:
    mcp = _build_mcp()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()