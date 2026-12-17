"""FastMCP stdio server exposing comedienne tools."""

from __future__ import annotations

import logging
import sys

from comedienne.analyze import analyze_source
from comedienne.cache import AnalysisCache, default_cache_dir
from comedienne.chapters import build_chapters_document, fetch_media_info
from comedienne.config import AnalyzeParams, default_model, default_ollama_host
from comedienne.ollama.client import list_installed_models
from comedienne.self_test import run_self_test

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
        min_confidence: float = 0.5,
        window_sec: float = 10.0,
        hop_sec: float = 5.0,
        use_prefilter: bool = True,
        start_sec: float | None = None,
        end_sec: float | None = None,
        ollama_host: str | None = None,
        no_raw_cache: bool = False,
        chapters: list[str] | None = None,
        skip_chapters: list[str] | None = None,
        speaker_ref: str | None = None,
        speaker_ref_range: str | None = None,
        speaker_threshold: float = 0.55,
        speaker_pad_trailing: float = 15.0,
        speaker_stride: float = 7.5,
    ) -> dict:
        """Analyze a video URL or local path for laughter and applause events."""
        params = AnalyzeParams(
            window_sec=window_sec,
            hop_sec=hop_sec,
            min_confidence=min_confidence,
            use_prefilter=use_prefilter,
            start_sec=start_sec,
            end_sec=end_sec,
            chapter_patterns=list(chapters or []),
            skip_chapter_patterns=list(skip_chapters or []),
            speaker_ref=speaker_ref,
            speaker_ref_range=speaker_ref_range,
            speaker_threshold=speaker_threshold,
            speaker_pad_trailing=speaker_pad_trailing,
            speaker_stride=speaker_stride,
        )
        cache = AnalysisCache(
            default_cache_dir(),
            enabled=True,
            keep_raw_cache=not no_raw_cache,
        )
        return analyze_source(
            url,
            model=model or default_model(),
            ollama_host=ollama_host or default_ollama_host(),
            params=params,
            cache=cache,
            keep_raw_cache=not no_raw_cache,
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
    def self_test(model: str | None = None, ollama_host: str | None = None) -> dict:
        """Verify dependencies and Ollama audio inference."""
        return run_self_test(model=model, ollama_host=ollama_host)

    return mcp


def main() -> None:
    mcp = _build_mcp()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()