"""Core analyze pipeline."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from comedienne.audioset.backend import AudioSetClassifier, scale_audioset_intensity
from comedienne.cache import AnalysisCache, default_cache_dir, window_cache_key
from comedienne.captions import (
    attach_preceding_text,
    fetch_captions_from_url,
    load_captions_file,
)
from comedienne.config import (
    AUDIOSET_MODEL_ID,
    AnalyzeParams,
    effective_min_applause,
    effective_min_laughter,
    resolve_backend,
)
from comedienne.events import WindowHit, build_output_document, merge_window_hits
from comedienne.ingest import VideoInfo, prepare_normalized_wav
from comedienne.ollama.client import OllamaClient, read_wav_segment
from comedienne.reaction_classes import (
    DEFAULT_EVENTS,
    thresholds_for_events,
)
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


def _result_to_hits(
    result: dict[str, Any],
    abs_ws: float,
    abs_we: float,
    *,
    active_events: tuple[str, ...],
    thresholds: dict[str, float],
) -> list[WindowHit]:
    meta = {
        k: result[k]
        for k in ("music_prob", "speech_prob", "music_gated")
        if k in result
    }
    hits: list[WindowHit] = []
    notes = str(result.get("notes", ""))
    for name in active_events:
        score = float(result.get(f"{name}_score", 0))
        conf = float(result.get(f"{name}_confidence", score))
        thr = thresholds.get(name, 0.5)
        if score >= thr or conf >= thr:
            hits.append(
                WindowHit(
                    name,
                    abs_ws,
                    abs_we,
                    score,
                    conf,
                    notes,
                    meta=meta,
                )
            )
    return hits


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
    keep_audio_cache: bool | None = None,
) -> dict[str, Any]:
    params = params or AnalyzeParams()
    if cache is None:
        cache = AnalysisCache(
            None,
            enabled=True,
            keep_raw_cache=True if keep_raw_cache is None else keep_raw_cache,
            keep_audio_cache=True if keep_audio_cache is None else keep_audio_cache,
        )
    else:
        if keep_raw_cache is not None:
            cache.keep_raw_cache = keep_raw_cache
        if keep_audio_cache is not None:
            cache.keep_audio_cache = keep_audio_cache

    resolved = resolve_backend(backend, model)  # type: ignore[arg-type]
    ollama_client: OllamaClient | None = None
    if resolved != "audioset":
        ollama_client = OllamaClient(ollama_host)

    ast_classifier: AudioSetClassifier | None = None
    if resolved == "audioset":
        model_id = model if model else AUDIOSET_MODEL_ID
        ast_classifier = AudioSetClassifier(
            model_id=model_id,
            device=params.device,
            batch_size=params.audioset_batch_size,
        )
        display_model = model_id
    else:
        display_model = model

    min_laugh = effective_min_laughter(params, resolved)
    min_app = effective_min_applause(params, resolved)
    active_events = params.active_events or DEFAULT_EVENTS
    min_app_param = min_app if resolved == "audioset" else params.min_applause_confidence
    min_laugh_param = min_laugh if resolved == "audioset" else params.min_confidence
    event_thresholds = thresholds_for_events(
        active_events,
        min_confidence=min_laugh_param,
        min_applause_confidence=min_app_param,
        per_event_overrides=params.event_thresholds or None,
    )

    t0 = time.perf_counter()
    caption_track = None
    caption_status: dict[str, Any] = {}
    plan = None
    norm_start = params.start_sec
    norm_end = params.end_sec
    time_offset = params.start_sec or 0.0
    targeting_stats: dict[str, Any] = {}
    fingerprint = ""

    try:
        if params.captions_file:
            try:
                caption_track = load_captions_file(params.captions_file)
                caption_status["captions"] = "file"
                caption_status["captions_file"] = params.captions_file
            except Exception as e:
                caption_status["captions"] = "file_failed"
                caption_status["captions_detail"] = str(e)[:300]
        elif params.with_captions:
            caption_track, caption_status = fetch_captions_from_url(
                source,
                cookies_from_browser=cookies_from_browser,
                cookies_file=cookies_file,
            )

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

        results_by_index: dict[int, dict[str, Any]] = {}
        pending: list[tuple[int, float, float, str]] = []

        for i, (ws, we) in enumerate(windows):
            abs_ws = ws + time_offset
            abs_we = we + time_offset
            key = window_cache_key(
                fingerprint,
                display_model,
                params.window_sec,
                params.hop_sec,
                abs_ws,
                abs_we,
                resolved,
                music_gate=params.music_gate if resolved == "audioset" else None,
                active_events=active_events if resolved == "audioset" else None,
            )
            cached = cache.get_window_result(key)
            if cached is not None:
                results_by_index[i] = cached
            else:
                pending.append((i, ws, we, key))

        if pending and resolved == "audioset":
            assert ast_classifier is not None
            batch_out = ast_classifier.classify_windows(
                wav_path,
                [(ws, we) for _, ws, we, _ in pending],
                music_gate=params.music_gate,
                active_events=active_events,
            )
            for (idx, _ws, _we, key), result in zip(pending, batch_out, strict=True):
                cache.set_window_result(key, result)
                results_by_index[idx] = result
            _log_progress(f"  windows {len(windows)}/{len(windows)}", progress)
        elif pending:
            assert ollama_client is not None
            for n, (idx, ws, we, key) in enumerate(pending, start=1):
                wav_bytes = read_wav_segment(wav_path, ws, we)
                if resolved == "systemone":
                    result = ollama_client.systemone_classify_window(display_model, wav_bytes)
                else:
                    result = ollama_client.chat_classify_window(display_model, wav_bytes)
                cache.set_window_result(key, result)
                results_by_index[idx] = result
                if n % 20 == 0 or n == len(pending):
                    _log_progress(
                        f"  windows {len(results_by_index)}/{len(windows)}",
                        progress,
                    )

        hits: list[WindowHit] = []
        for i, (ws, we) in enumerate(windows):
            result = results_by_index[i]
            abs_ws = ws + time_offset
            abs_we = we + time_offset
            if resolved != "audioset":
                hits.extend(
                    _result_to_hits(
                        result,
                        abs_ws,
                        abs_we,
                        active_events=("laughter", "applause"),
                        thresholds={
                            "laughter": min_laugh,
                            "applause": min_app,
                        },
                    )
                )
            else:
                hits.extend(
                    _result_to_hits(
                        result,
                        abs_ws,
                        abs_we,
                        active_events=active_events,
                        thresholds=event_thresholds,
                    )
                )

        intensity_scale = scale_audioset_intensity if resolved == "audioset" else None
        events = merge_window_hits(
            hits,
            envelope,
            envelope_time_offset=time_offset,
            merge_gap_sec=params.merge_gap_sec,
            min_confidence=min_laugh,
            min_applause_confidence=min_app,
            event_thresholds=event_thresholds,
            intensity_weights=params.intensity_weights,
            model_intensity_scale=intensity_scale,
        )
        attach_preceding_text(
            events,
            caption_track,
            caption_window=params.caption_window,
        )

        elapsed = time.perf_counter() - t0
        stats: dict[str, Any] = {
            "total_windows": total_windows,
            "prefiltered_windows": prefiltered_windows,
            "elapsed_sec": round(elapsed, 2),
        }
        if targeting_stats:
            stats.update(targeting_stats)
        if resolved == "audioset" and ast_classifier is not None:
            stats["audioset_device"] = ast_classifier.torch_device
        if caption_status:
            stats.update(caption_status)
        stats["active_events"] = list(active_events)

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

        host = ollama_client.host if ollama_client is not None else ""
        return build_output_document(
            video=video,
            model=display_model,
            backend=resolved,
            params=params,
            stats=stats,
            events=events,
            ollama_host=host,
        )
    finally:
        if fingerprint and not cache.keep_audio_cache:
            cache.release_ephemeral_audio(fingerprint)


def video_info_to_dict(info: VideoInfo) -> dict[str, Any]:
    return asdict(info)