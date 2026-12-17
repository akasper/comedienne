"""Resolve chapter + speaker target segments before Ollama window scoring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from comedienne.chapters import (
    ChapterSelectionError,
    resolve_chapter_segments,
)
from comedienne.config import AnalyzeParams
from comedienne.ingest import VideoInfo, is_local_media
from comedienne.segments import (
    TimeSegment,
    intersect_prefilter_regions,
    intersect_segments_with_bounds,
    segments_span,
    segments_to_json,
    segments_to_prefilter_regions,
    total_segment_duration,
)
from comedienne.signal import PrefilterRegion, prefilter_candidate_regions


@dataclass
class TargetingPlan:
    """How to normalize audio and which regions to score."""

    normalize_start: float | None
    normalize_end: float | None
    time_offset: float
    target_segments_absolute: list[TimeSegment]
    chapter_segments_absolute: list[TimeSegment]
    speaker_segments_absolute: list[TimeSegment]
    metadata: dict[str, Any]
    source_media_path: Path | None


def _full_video_bounds(info_duration: float) -> tuple[float | None, float | None]:
    if info_duration > 0:
        return 0.0, info_duration
    return None, None


def resolve_targeting(
    source: str,
    params: AnalyzeParams,
    *,
    cookies_from_browser: str | None = None,
    cookies_file: str | None = None,
    info: VideoInfo | None = None,
    source_media_path: Path | None = None,
) -> TargetingPlan:
    user_start = params.start_sec
    user_end = params.end_sec
    include_ch = params.chapter_patterns
    exclude_ch = params.skip_chapter_patterns
    wants_chapters = bool(include_ch or exclude_ch)

    chapter_meta: dict[str, Any] = {}
    chapter_segments: list[TimeSegment] = []
    media_info = info

    if wants_chapters:
        media_info, _all_ch, chapter_segments, chapter_meta = resolve_chapter_segments(
            source,
            include_patterns=include_ch,
            exclude_patterns=exclude_ch,
            bounds_start=user_start,
            bounds_end=user_end,
            cookies_from_browser=cookies_from_browser,
            cookies_file=cookies_file,
        )
    elif params.speaker_ref or params.speaker_ref_range:
        from comedienne.chapters import fetch_media_info
        from comedienne.ingest import ingest_local

        if is_local_media(source):
            _path, media_info = ingest_local(source)
        else:
            media_info, _ = fetch_media_info(
                source,
                cookies_from_browser=cookies_from_browser,
                cookies_file=cookies_file,
            )

    if media_info is None:
        raise RuntimeError("Video metadata required for targeting")

    duration = media_info.duration_sec or 0.0
    bounds_lo = user_start
    bounds_hi = user_end
    if bounds_lo is None and bounds_hi is None and duration > 0:
        bounds_lo, bounds_hi = _full_video_bounds(duration)

    if include_ch or (exclude_ch and chapter_segments):
        active_segments = chapter_segments
    else:
        # No chapter filter, or skip-chapter with no metadata: whole analysis bounds
        if bounds_lo is not None or bounds_hi is not None:
            lo = bounds_lo if bounds_lo is not None else 0.0
            hi = bounds_hi if bounds_hi is not None else (duration or lo + 1.0)
            active_segments = [TimeSegment(lo, hi, "full")]
        elif duration > 0:
            active_segments = [TimeSegment(0.0, duration, "full")]
        else:
            active_segments = []

    if exclude_ch and not include_ch and chapter_meta.get("skip_chapter_no_metadata"):
        chapter_meta.setdefault(
            "notes",
            "No chapter metadata on this source; --skip-chapter ignored (full video).",
        )

    # Narrow normalization only when --chapter selects explicit ranges (not skip-only).
    span = segments_span(active_segments)
    if include_ch and span:
        norm_start = span[0]
        norm_end = span[1]
        if user_start is not None:
            norm_start = max(norm_start, user_start)
        if user_end is not None:
            norm_end = min(norm_end, user_end)
    else:
        norm_start = user_start
        norm_end = user_end

    time_offset = norm_start or 0.0

    meta: dict[str, Any] = {"targeting": chapter_meta}
    meta["chapter_segments"] = segments_to_json(chapter_segments)

    return TargetingPlan(
        normalize_start=norm_start,
        normalize_end=norm_end,
        time_offset=time_offset,
        target_segments_absolute=active_segments,
        chapter_segments_absolute=chapter_segments,
        speaker_segments_absolute=[],
        metadata=meta,
        source_media_path=source_media_path or media_info.source_path
        or (Path(source).resolve() if is_local_media(source) else None),
    )


def apply_speaker_targeting(
    plan: TargetingPlan,
    params: AnalyzeParams,
    *,
    wav_path: Path,
    cache_root: Path,
) -> TargetingPlan:
    if not params.speaker_ref and not params.speaker_ref_range:
        return plan
    from comedienne.speaker import speaker_regions_or_raise

    media = plan.source_media_path
    if media is None or not media.is_file():
        raise RuntimeError(
            "Speaker reference from video timestamps requires access to the source media file."
        )

    scan_regions = plan.target_segments_absolute
    if not scan_regions:
        lo = plan.time_offset
        hi = plan.normalize_end or lo + 3600.0
        scan_regions = [TimeSegment(lo, hi, "scan")]

    speaker_segments, sp_meta = speaker_regions_or_raise(
        wav_path,
        source_media_path=media,
        speaker_ref=params.speaker_ref,
        speaker_ref_range=params.speaker_ref_range,
        scan_regions_absolute=scan_regions,
        time_offset=plan.time_offset,
        cache_root=cache_root,
        threshold=params.speaker_threshold,
        pad_leading=params.speaker_pad_leading,
        pad_trailing=params.speaker_pad_trailing,
        stride_sec=params.speaker_stride,
    )
    combined = intersect_segments_with_bounds(
        speaker_segments,
        start_sec=plan.normalize_start,
        end_sec=plan.normalize_end,
    )
    plan.speaker_segments_absolute = combined
    plan.target_segments_absolute = combined if combined else []
    plan.metadata.setdefault("targeting", {}).update(sp_meta)
    plan.metadata["speaker_segments"] = segments_to_json(combined)
    return plan


def regions_for_analysis(
    envelope,
    plan: TargetingPlan,
    params: AnalyzeParams,
) -> tuple[list[PrefilterRegion] | None, dict[str, Any]]:
    """Build prefilter regions (slice-relative) for window generation."""
    duration = envelope.duration_sec()
    targeting_used = bool(
        plan.chapter_segments_absolute
        or plan.speaker_segments_absolute
        or params.chapter_patterns
        or params.skip_chapter_patterns
        or params.speaker_ref
        or params.speaker_ref_range
    )

    target_regions: list[PrefilterRegion] | None = None
    if plan.target_segments_absolute:
        target_regions = segments_to_prefilter_regions(
            plan.target_segments_absolute,
            time_offset=plan.time_offset,
        )
        target_regions = [
            PrefilterRegion(max(0, r.start_sec), min(duration, r.end_sec))
            for r in target_regions
            if r.end_sec > r.start_sec
        ]

    pf_regions = None
    if params.use_prefilter:
        pf_regions = prefilter_candidate_regions(envelope)

    if target_regions and pf_regions:
        regions = intersect_prefilter_regions(target_regions, pf_regions)
    elif target_regions:
        regions = target_regions
    elif pf_regions:
        regions = pf_regions
    else:
        regions = None

    full_dur = plan.metadata.get("full_duration_sec") or duration
    if plan.target_segments_absolute:
        analyzed = total_segment_duration(plan.target_segments_absolute)
    else:
        analyzed = duration
    if not plan.target_segments_absolute and targeting_used:
        analyzed = 0.0

    stats = {
        "targeting": {
            **plan.metadata.get("targeting", {}),
            "target_segments": segments_to_json(plan.target_segments_absolute),
            "analyzed_duration_sec": round(analyzed, 2),
            "full_duration_sec": round(full_dur, 2),
            "skipped_duration_sec": round(max(0.0, full_dur - analyzed), 2),
            "skipped_pct": round(
                (max(0.0, full_dur - analyzed) / full_dur * 100.0) if full_dur > 0 else 0.0,
                1,
            ),
        }
    }
    return regions, stats


__all__ = [
    "ChapterSelectionError",
    "TargetingPlan",
    "resolve_targeting",
    "apply_speaker_targeting",
    "regions_for_analysis",
]