"""Merge window hits into events; build output JSON."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from comedienne.config import AnalyzeParams
from comedienne.reaction_classes import DEFAULT_EVENTS
from comedienne.signal import (
    AudioEnvelope,
    combine_intensity,
    refine_event_bounds,
    relative_db_at,
)

EventType = Literal["laughter", "applause"]


@dataclass
class WindowHit:
    event_type: str
    start_sec: float
    end_sec: float
    model_score: float
    confidence: float
    notes: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


def merge_window_hits(
    hits: list[WindowHit],
    envelope: AudioEnvelope,
    *,
    envelope_time_offset: float = 0.0,
    merge_gap_sec: float = 2.0,
    min_confidence: float = 0.5,
    min_applause_confidence: float | None = None,
    event_thresholds: dict[str, float] | None = None,
    intensity_weights: dict[str, float] | None = None,
    model_intensity_scale: Callable[[float, str], float] | None = None,
) -> list[dict[str, Any]]:
    thr_map = dict(event_thresholds or {})
    app_thr = min_applause_confidence if min_applause_confidence is not None else min_confidence
    if "applause" not in thr_map:
        thr_map.setdefault("applause", app_thr)
    if "laughter" not in thr_map:
        thr_map.setdefault("laughter", min_confidence)

    def _threshold(hit: WindowHit) -> float:
        return thr_map.get(hit.event_type, min_confidence)

    def _passes(hit: WindowHit) -> bool:
        thr = _threshold(hit)
        return hit.confidence >= thr or hit.model_score >= thr

    by_type: dict[str, list[WindowHit]] = {}
    for h in hits:
        if not _passes(h):
            continue
        by_type.setdefault(h.event_type, []).append(h)

    events: list[dict[str, Any]] = []
    for etype, group in by_type.items():
        if not group:
            continue
        group.sort(key=lambda x: x.start_sec)
        merged: list[WindowHit] = [group[0]]
        for h in group[1:]:
            last = merged[-1]
            if h.start_sec <= last.end_sec + merge_gap_sec:
                merged[-1] = WindowHit(
                    event_type=etype,
                    start_sec=last.start_sec,
                    end_sec=max(last.end_sec, h.end_sec),
                    model_score=max(last.model_score, h.model_score),
                    confidence=max(last.confidence, h.confidence),
                    notes=last.notes or h.notes,
                    meta={**last.meta, **h.meta},
                )
            else:
                merged.append(h)

        for m in merged:
            env_rs = m.start_sec - envelope_time_offset
            env_re = m.end_sec - envelope_time_offset
            rs_rel, re_rel = refine_event_bounds(envelope, env_rs, env_re)
            rs = rs_rel + envelope_time_offset
            re = re_rel + envelope_time_offset
            dur = max(0.1, re - rs)
            rel_db = relative_db_at(envelope, rs_rel, re_rel)
            model_for_intensity = m.model_score
            if model_intensity_scale is not None:
                model_for_intensity = model_intensity_scale(m.model_score, etype)
            intensity = combine_intensity(
                model_for_intensity,
                rel_db,
                dur,
                weights=intensity_weights,
            )
            conf = float(max(0.0, min(1.0, m.confidence)))
            ev: dict[str, Any] = {
                "type": etype,
                "start_sec": round(rs, 2),
                "end_sec": round(re, 2),
                "duration_sec": round(dur, 2),
                "intensity": round(intensity, 3),
                "confidence": round(conf, 3),
                "relative_db": round(rel_db, 2),
                "notes": m.notes,
            }
            for key in ("music_prob", "speech_prob"):
                if key in m.meta:
                    ev[key] = round(float(m.meta[key]), 4)
            events.append(ev)

    events.sort(key=lambda e: (e["start_sec"], e["type"]))
    return events


def build_output_document(
    *,
    video: dict[str, Any],
    model: str,
    backend: str,
    params: AnalyzeParams,
    stats: dict[str, Any],
    events: list[dict[str, Any]],
    ollama_host: str,
    extra_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    active = params.active_events or DEFAULT_EVENTS
    param_blob = {
        "window_sec": params.window_sec,
        "hop_sec": params.hop_sec,
        "min_confidence": params.min_confidence,
        "use_prefilter": params.use_prefilter,
        "start_sec": params.start_sec,
        "end_sec": params.end_sec,
        "merge_gap_sec": params.merge_gap_sec,
        "chapter_patterns": params.chapter_patterns,
        "skip_chapter_patterns": params.skip_chapter_patterns,
        "speaker_ref": params.speaker_ref,
        "speaker_ref_range": params.speaker_ref_range,
        "speaker_threshold": params.speaker_threshold,
        "speaker_pad_leading": params.speaker_pad_leading,
        "speaker_pad_trailing": params.speaker_pad_trailing,
        "speaker_stride": params.speaker_stride,
        "music_gate": params.music_gate,
        "device": params.device,
        "audioset_batch_size": params.audioset_batch_size,
        "min_applause_confidence": params.min_applause_confidence,
        "intensity_weights": params.intensity_weights,
        "events": list(active),
        "preset": params.preset,
        "with_captions": params.with_captions,
        "captions_file": params.captions_file,
        "caption_window": params.caption_window,
        "output_format": params.output_format,
        "ollama_host": ollama_host,
    }
    if extra_params:
        param_blob.update(extra_params)
    return {
        "schema_version": "1.0",
        "video": video,
        "model": model,
        "backend": backend,
        "params": param_blob,
        "stats": stats,
        "events": events,
    }