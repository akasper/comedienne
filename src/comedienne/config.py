"""Environment and default configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

from comedienne.reaction_classes import DEFAULT_EVENTS

BackendKind = Literal["auto", "audioset", "systemone", "chat"]
ResolvedBackend = Literal["audioset", "systemone", "chat"]

AUDIOSET_MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"

# Models known to accept audio via Ollama (systemone or images-field chat).
KNOWN_AUDIO_MODELS: frozenset[str] = frozenset(
    {
        "d1-omni",
        "d1-omni:600m",
        "d1-omni:2b",
        "lfm3-omni",
        "lfm3-omni:2b",
        "gemma4:e2b",
        "gemma4:e4b",
        "gemma4",
        "qwen2.5-omni",
    }
)

SYSTEMONE_MODEL_PREFIXES = ("d1-omni",)
CHAT_AUDIO_MODEL_PREFIXES = ("gemma4", "lfm3-omni")

DeviceKind = Literal["auto", "mps", "cuda", "cpu"]

AUDIOSET_WINDOW_SEC = 6.0
AUDIOSET_HOP_SEC = 2.0
OLLAMA_WINDOW_SEC = 10.0
OLLAMA_HOP_SEC = 5.0

AUDIOSET_MIN_LAUGHTER = 0.10
AUDIOSET_MIN_APPLAUSE = 0.15
OLLAMA_MIN_CONFIDENCE = 0.5

DEFAULT_MUSIC_GATE = 0.35
DEFAULT_AUDIOSET_BATCH_SIZE = 16


def default_ollama_host() -> str:
    return os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")


def default_model() -> str:
    """Default model name for the active backend (AudioSet HF id when using audioset)."""
    backend = default_backend()
    if backend in ("auto", "audioset"):
        return os.environ.get("COMEDIENNE_AUDIOSET_MODEL", AUDIOSET_MODEL_ID)
    return os.environ.get("OLLAMA_MODEL", "d1-omni:600m")


def default_backend() -> BackendKind:
    raw = os.environ.get("COMEDIENNE_BACKEND", "auto").lower()
    if raw in ("auto", "audioset", "systemone", "chat"):
        return raw  # type: ignore[return-value]
    return "auto"


@dataclass
class AnalyzeParams:
    window_sec: float = OLLAMA_WINDOW_SEC
    hop_sec: float = OLLAMA_HOP_SEC
    min_confidence: float = OLLAMA_MIN_CONFIDENCE
    min_applause_confidence: float | None = None
    use_prefilter: bool = False
    start_sec: float | None = None
    end_sec: float | None = None
    merge_gap_sec: float = 2.0
    chapter_patterns: list[str] = field(default_factory=list)
    skip_chapter_patterns: list[str] = field(default_factory=list)
    speaker_ref: str | None = None
    speaker_ref_range: str | None = None
    speaker_threshold: float = 0.55
    speaker_pad_leading: float = 2.0
    speaker_pad_trailing: float = 15.0
    speaker_stride: float = 7.5
    music_gate: float = DEFAULT_MUSIC_GATE
    device: DeviceKind = "auto"
    audioset_batch_size: int = DEFAULT_AUDIOSET_BATCH_SIZE
    intensity_weights: dict[str, float] = field(
        default_factory=lambda: {
            "model": 0.55,
            "loudness": 0.35,
            "duration": 0.10,
        }
    )
    active_events: tuple[str, ...] = field(default_factory=lambda: DEFAULT_EVENTS)
    preset: str | None = None
    event_thresholds: dict[str, float] = field(default_factory=dict)
    with_captions: bool = False
    captions_file: str | None = None
    caption_window: float = 20.0
    output_format: str = "json"


def resolve_backend(backend: BackendKind, model: str) -> ResolvedBackend:
    if backend == "audioset":
        return "audioset"
    if backend == "systemone":
        return "systemone"
    if backend == "chat":
        return "chat"
    if backend == "auto":
        return "audioset"
    return "audioset"


def effective_min_laughter(params: AnalyzeParams, backend: ResolvedBackend) -> float:
    if backend == "audioset":
        if params.min_confidence != OLLAMA_MIN_CONFIDENCE:
            return params.min_confidence
        return AUDIOSET_MIN_LAUGHTER
    return params.min_confidence


def effective_min_applause(params: AnalyzeParams, backend: ResolvedBackend) -> float:
    if backend == "audioset":
        if params.min_applause_confidence is not None:
            return params.min_applause_confidence
        return AUDIOSET_MIN_APPLAUSE
    return params.min_confidence


def apply_backend_timing_defaults(
    params: AnalyzeParams,
    backend: ResolvedBackend,
    *,
    window: float | None,
    hop: float | None,
    min_confidence: float | None,
    min_applause_confidence: float | None,
) -> AnalyzeParams:
    """Apply per-backend defaults when CLI/MCP did not override window/hop/thresholds."""
    if backend == "audioset":
        if window is None:
            params.window_sec = AUDIOSET_WINDOW_SEC
        else:
            params.window_sec = window
        if hop is None:
            params.hop_sec = AUDIOSET_HOP_SEC
        else:
            params.hop_sec = hop
        if min_confidence is None:
            params.min_confidence = AUDIOSET_MIN_LAUGHTER
        else:
            params.min_confidence = min_confidence
        if min_applause_confidence is not None:
            params.min_applause_confidence = min_applause_confidence
        else:
            params.min_applause_confidence = AUDIOSET_MIN_APPLAUSE
    else:
        params.window_sec = window if window is not None else OLLAMA_WINDOW_SEC
        params.hop_sec = hop if hop is not None else OLLAMA_HOP_SEC
        params.min_confidence = (
            min_confidence if min_confidence is not None else OLLAMA_MIN_CONFIDENCE
        )
        params.min_applause_confidence = min_applause_confidence
    return params