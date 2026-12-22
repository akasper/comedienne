"""MIT AudioSet AST multi-label classifier backend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from comedienne.config import AUDIOSET_MODEL_ID, DeviceKind
from comedienne.reaction_classes import (
    DEFAULT_EVENTS,
    MUSIC_GATE_AFFECTED,
    REACTION_LABELS,
    scale_event_intensity,
)
from comedienne.signal import SAMPLE_RATE, load_mono_wav

LAUGHTER_LABELS = REACTION_LABELS["laughter"]
APPLAUSE_LABELS = REACTION_LABELS["applause"] + ("Cheering", "Clapping")
MUSIC_LABEL = "Music"
SPEECH_LABEL = "Speech"

EventKind = Literal["laughter", "applause"]


def resolve_torch_device(device: DeviceKind) -> str:
    import torch

    if device != "auto":
        return device
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _max_label_prob(probs: np.ndarray, label2id: dict[str, int], labels: tuple[str, ...]) -> float:
    vals: list[float] = []
    for name in labels:
        idx = label2id.get(name)
        if idx is not None:
            vals.append(float(probs[idx]))
    return max(vals) if vals else 0.0


def event_score(
    probs: np.ndarray,
    label2id: dict[str, int],
    event_name: str,
) -> float:
    labels = REACTION_LABELS.get(event_name, ())
    return _max_label_prob(probs, label2id, labels)


def aggregate_ast_probs(
    probs: np.ndarray,
    label2id: dict[str, int],
    *,
    music_gate: float,
    active_events: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Map a single window's sigmoid probabilities to comedienne window result."""
    active = active_events or DEFAULT_EVENTS
    scores: dict[str, float] = {
        name: event_score(probs, label2id, name) for name in active
    }
    music = _max_label_prob(probs, label2id, (MUSIC_LABEL,))
    speech = _max_label_prob(probs, label2id, (SPEECH_LABEL,))
    gated = music >= music_gate
    notes = ""
    if gated:
        notes = f"music_gate (P(Music)={music:.4f})"
        for name in active:
            if name in MUSIC_GATE_AFFECTED:
                scores[name] = 0.0

    out: dict[str, Any] = {
        "music_prob": music,
        "speech_prob": speech,
        "music_gated": gated,
        "notes": notes,
        "backend": "audioset",
        "active_events": list(active),
    }
    for name, score in scores.items():
        out[f"{name}_score"] = score
        out[f"{name}_confidence"] = score

    # Legacy keys for Ollama parity and existing tests
    out["laughter_score"] = scores.get("laughter", 0.0)
    out["applause_score"] = scores.get("applause", 0.0)
    out["laughter_confidence"] = out["laughter_score"]
    out["applause_confidence"] = out["applause_score"]
    return out


def scale_audioset_intensity(score: float, event_type: str) -> float:
    """Spread low AST probabilities into a usable 0–1 intensity input."""
    return scale_event_intensity(score, event_type)


@dataclass
class AudioSetClassifier:
    model_id: str = AUDIOSET_MODEL_ID
    device: DeviceKind = "auto"
    batch_size: int = 16

    _model: Any = None
    _feature_extractor: Any = None
    _label2id: dict[str, int] | None = None
    _torch_device: str | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch  # noqa: F401 — used via resolve_torch_device path
        from transformers import ASTForAudioClassification, AutoFeatureExtractor

        self._torch_device = resolve_torch_device(self.device)
        self._feature_extractor = AutoFeatureExtractor.from_pretrained(self.model_id)
        self._model = ASTForAudioClassification.from_pretrained(self.model_id)
        self._model.to(self._torch_device)
        self._model.eval()
        config_labels = self._model.config.id2label
        self._label2id = {str(v): int(k) for k, v in config_labels.items()}

    @property
    def torch_device(self) -> str:
        self._ensure_loaded()
        assert self._torch_device is not None
        return self._torch_device

    def check_environment(self) -> dict[str, Any]:
        """Lightweight dependency probe for doctor/self-test."""
        out: dict[str, Any] = {"ok": False}
        try:
            import soundfile  # noqa: F401
            import torch
            import transformers  # noqa: F401

            device = resolve_torch_device(self.device)
            out["torch"] = torch.__version__
            out["device"] = device
            out["mps"] = bool(torch.backends.mps.is_available())
            out["cuda"] = bool(torch.cuda.is_available())
            out["ok"] = True
        except ImportError as e:
            out["detail"] = str(e)
        return out

    def _segment_arrays(
        self,
        samples: np.ndarray,
        sample_rate: int,
        windows: list[tuple[float, float]],
    ) -> list[np.ndarray]:
        chunks: list[np.ndarray] = []
        for ws, we in windows:
            i0 = int(ws * sample_rate)
            i1 = int(we * sample_rate)
            chunks.append(samples[i0:i1])
        return chunks

    def classify_windows(
        self,
        wav_path,
        windows: list[tuple[float, float]],
        *,
        music_gate: float,
        active_events: tuple[str, ...] | None = None,
    ) -> list[dict[str, Any]]:
        if not windows:
            return []
        self._ensure_loaded()
        import torch

        assert self._label2id is not None
        samples, sr = load_mono_wav(wav_path)
        if sr != SAMPLE_RATE:
            raise ValueError(f"Expected {SAMPLE_RATE} Hz WAV, got {sr}")

        chunks = self._segment_arrays(samples, sr, windows)
        results: list[dict[str, Any]] = []
        batch_size = max(1, self.batch_size)

        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start : start + batch_size]
            inputs = self._feature_extractor(
                batch_chunks,
                sampling_rate=sr,
                return_tensors="pt",
                padding=True,
            )
            inputs = {k: v.to(self._torch_device) for k, v in inputs.items()}
            with torch.no_grad():
                logits = self._model(**inputs).logits
                probs = torch.sigmoid(logits).cpu().numpy()
            for row in probs:
                results.append(
                    aggregate_ast_probs(
                        row,
                        self._label2id,
                        music_gate=music_gate,
                        active_events=active_events,
                    )
                )
        return results