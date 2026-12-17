"""Core analyze pipeline."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from comedienne.cache import AnalysisCache, default_cache_dir, window_cache_key
from comedienne.config import AnalyzeParams, resolve_backend
from comedienne.events import WindowHit, build_output_document, merge_window_hits
from comedienne.ingest import VideoInfo, prepare_normalized_wav
from comedienne.ollama.client import OllamaClient, read_wav_segment
from comedienne.signal import (
    compute_envelope_from_wav,
    prefilter_candidate_regions,
    windows_for_analysis,
)
from comedienne.targeting import (
    apply_speaker_targeting,
    regions_for_analysis,
    resolve_targeting,
)

ProgressFn = Callable[[str], None]


def _log_progress(msg: str, progress: ProgressFn | None) -> None:
    if progress:
        progress(msg)
    else:
        print(msg, file=sys.stderr)


def _uses_targeting(params: AnalyzeParams) -> bool:
    return bool(
        params.chapter_patterns
        or params.skip_chapter_patterns
        or params.speaker_ref
        or params.speaker_ref_range
    )


def analyze_source(
    source: str,
    *,
    model: str,
    backend: str = "auto",
    ollama_host: str | None = None,
    params: AnalyzeParams | None = None,
    cache: AnalysisCache | None = None,
    cookies_from_browser: str | None = None,
    cookies_file: str | None = None,
    progress: ProgressFn | None = None,
    keep_raw_cache: bool | None = None,
) -> dict[str, Any]:
    params = params or AnalyzeParams()
    if cache is None:
        cache = AnalysisCache(
            None,
            enabled=True,
            keep_raw_cache=True if keep_raw_cache is None else keep_raw_cache,
        )
    elif keep_raw_cache is not None:
        cache.keep_raw_cache = keep_raw_cache
    client = OllamaClient(ollama_host)
    resolved = resolve_backend(backend, model)  # type: ignore[arg-type]

    t0 = time.perf_counter()
    plan = None
    norm_start = params.start_sec
    norm_end = params.end_sec
    time_offset = params.start_sec or 0.0
    targeting_stats: dict[str, Any] = {}

    if _uses_targeting(params):
        plan = resolve_targeting(
            source,
            params,
            cookies_from_browser=cookies_from_browser,
            cookies_file=cookies_file,
        )
        norm_start = plan.normalize_start
        norm_end = plan.normalize_end
        time_offset = plan.time_offset

    wav_path, info, fingerprint = prepare_normalized_wav(
        source,
        cache,
        cookies_from_browser=cookies_from_browser,
        cookies_file=cookies_file,
        start_sec=norm_start,
        end_sec=norm_end,
    )

    if plan is not None:
        plan.source_media_path = info.source_path or plan.source_media_path
        plan.metadata["full_duration_sec"] = info.duration_sec
        if params.speaker_ref or params.speaker_ref_range:
            _log_progress("Scanning for target speaker segments…", progress)
            cache_root = cache.root if cache.root else default_cache_dir()
            plan = apply_speaker_targeting(
                plan,
                params,
                wav_path=wav_path,
                cache_root=cache_root,
            )

    envelope = compute_envelope_from_wav(wav_path)
    sliced_duration = envelope.duration_sec()
    full_duration = info.duration_sec or sliced_duration
    if norm_start is not None or norm_end is not None:
        clip_end = norm_end if norm_end is not None else full_duration
        analysis_duration = max(0.0, clip_end - time_offset)
    else:
        analysis_duration = sliced_duration
    analysis_duration = min(analysis_duration, sliced_duration)

    window_regions = None
    if plan is not None:
        window_regions, targeting_stats = regions_for_analysis(envelope, plan, params)
    elif params.use_prefilter:
        window_regions = prefilter_candidate_regions(envelope)

    all_windows = windows_for_analysis(
        analysis_duration,
        params.window_sec,
        params.hop_sec,
        None,
        None,
        None,
    )
    windows = windows_for_analysis(
        analysis_duration,
        params.window_sec,
        params.hop_sec,
        window_regions,
        None,
        None,
    )
    total_windows = len(all_windows)
    prefiltered_windows = len(windows)

    _log_progress(
        f"Analyzing {info.title[:60]} — {prefiltered_windows}/{total_windows} windows "
        f"({resolved} backend)",
        progress,
    )

    hits: list[WindowHit] = []

    for i, (ws, we) in enumerate(windows):
        abs_ws = ws + time_offset
        abs_we = we + time_offset
        key = window_cache_key(
            fingerprint,
            model,
            params.window_sec,
            params.hop_sec,
            abs_ws,
            abs_we,
            resolved,
        )
        cached = cache.get_window_result(key)
        if cached is None:
            wav_bytes = read_wav_segment(wav_path, ws, we)
            if resolved == "systemone":
                result = client.systemone_classify_window(model, wav_bytes)
            else:
                result = client.chat_classify_window(model, wav_bytes)
            cache.set_window_result(key, result)
        else:
            result = cached

        laugh_score = float(result.get("laughter_score", 0))
        app_score = float(result.get("applause_score", 0))
        if laugh_score >= params.min_confidence:
            hits.append(
                WindowHit(
                    "laughter",
                    abs_ws,
                    abs_we,
                    laugh_score,
                    float(result.get("laughter_confidence", laugh_score)),
                    str(result.get("notes", "")),
                )
            )
        if app_score >= params.min_confidence:
            hits.append(
                WindowHit(
                    "applause",
                    abs_ws,
                    abs_we,
                    app_score,
                    float(result.get("applause_confidence", app_score)),
                    str(result.get("notes", "")),
                )
            )

        if (i + 1) % 20 == 0 or i + 1 == len(windows):
            _log_progress(f"  windows {i + 1}/{len(windows)}", progress)

    events = merge_window_hits(
        hits,
        envelope,
        envelope_time_offset=time_offset,
        merge_gap_sec=params.merge_gap_sec,
        min_confidence=params.min_confidence,
        intensity_weights=params.intensity_weights,
    )

    elapsed = time.perf_counter() - t0
    stats: dict[str, Any] = {
        "total_windows": total_windows,
        "prefiltered_windows": prefiltered_windows,
        "elapsed_sec": round(elapsed, 2),
    }
    if targeting_stats:
        stats.update(targeting_stats)

    video: dict[str, Any] = {
        "url": info.url,
        "id": info.id,
        "title": info.title,
        "uploader": info.uploader,
        "duration_sec": round(full_duration, 2),
        "extractor": info.extractor,
    }
    if norm_start is not None or norm_end is not None:
        slice_end = norm_end if norm_end is not None else full_duration
        video["analysis_slice_sec"] = {
            "start": round(time_offset, 2),
            "end": round(slice_end, 2),
            "duration": round(analysis_duration, 2),
        }

    return build_output_document(
        video=video,
        model=model,
        backend=resolved,
        params=params,
        stats=stats,
        events=events,
        ollama_host=client.host,
    )


def video_info_to_dict(info: VideoInfo) -> dict[str, Any]:
    return asdict(info)