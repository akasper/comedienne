"""FastMCP stdio server exposing comedienne tools."""

from __future__ import annotations

import logging
import sys

from comedienne.analyze import analyze_source
from comedienne.cache import AnalysisCache, default_cache_dir
from comedienne.chapters import build_chapters_document, fetch_media_info
from comedienne.config import (
    AnalyzeParams,
    apply_backend_timing_defaults,
    default_model,
    default_ollama_host,
    resolve_backend,
)
from comedienne.ollama.client import list_installed_models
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
    ) -> dict:
        """Analyze a video URL or local path for laughter and applause events."""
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
        cache = AnalysisCache(
            default_cache_dir(),
            enabled=True,
            keep_raw_cache=not no_raw_cache,
            keep_audio_cache=not no_audio_cache,
        )
        return analyze_source(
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
        """Check ffmpeg/yt-dlp/AudioSet; Ollama optional unless using Ollama backends."""
        return run_doctor(backend=backend)

    return mcp


def main() -> None:
    mcp = _build_mcp()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()