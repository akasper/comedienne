"""Environment and default configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

BackendKind = Literal["auto", "systemone", "chat"]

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


def default_ollama_host() -> str:
    return os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")


def default_model() -> str:
    return os.environ.get("OLLAMA_MODEL", "d1-omni:600m")


def default_backend() -> BackendKind:
    raw = os.environ.get("COMEDIENNE_BACKEND", "auto").lower()
    if raw in ("auto", "systemone", "chat"):
        return raw  # type: ignore[return-value]
    return "auto"


@dataclass
class AnalyzeParams:
    window_sec: float = 10.0
    hop_sec: float = 5.0
    min_confidence: float = 0.5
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
    intensity_weights: dict[str, float] = field(
        default_factory=lambda: {
            "model": 0.55,
            "loudness": 0.35,
            "duration": 0.10,
        }
    )


def resolve_backend(backend: BackendKind, model: str) -> Literal["systemone", "chat"]:
    if backend == "systemone":
        return "systemone"
    if backend == "chat":
        return "chat"
    lower = model.lower()
    for prefix in SYSTEMONE_MODEL_PREFIXES:
        if lower.startswith(prefix) or prefix in lower:
            return "systemone"
    for prefix in CHAT_AUDIO_MODEL_PREFIXES:
        if lower.startswith(prefix) or prefix in lower:
            return "chat"
    return "chat"