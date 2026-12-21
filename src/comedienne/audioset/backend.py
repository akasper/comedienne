"""MIT AudioSet AST multi-label classifier backend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from comedienne.config import AUDIOSET_MODEL_ID, DeviceKind
from comedienne.signal import SAMPLE_RATE, load_mono_wav

LAUGHTER_LABELS = (
    "Laughter",
    "Chuckle, chortle",
    "Giggle",
    "Snicker",
    "Belly laugh",
    "Baby laughter",
)
APPLAUSE_LABELS = ("Applause", "Cheering", "Clapping")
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


def aggregate_ast_probs(
    probs: np.ndarray,
    label2id: dict[str, int],
    *,
    music_gate: float,
) -> dict[str, Any]:
    """Map a single window's sigmoid probabilities to comedienne window result."""
    laughter = _max_label_prob(probs, label2id, LAUGHTER_LABELS)
    applause = _max_label_prob(probs, label2id, APPLAUSE_LABELS)
    music = _max_label_prob(probs, label2id, (MUSIC_LABEL,))
    speech = _max_label_prob(probs, label2id, (SPEECH_LABEL,))
    gated = music >= music_gate
    notes = ""
    if gated:
        notes = f"music_gate (P(Music)={music:.4f})"
        laughter = 0.0
        applause = 0.0
    return {
        "laughter_score": laughter,
        "applause_score": applause,
        "laughter_confidence": laughter,
        "applause_confidence": applause,
        "music_prob": music,
        "speech_prob": speech,
        "music_gated": gated,
        "notes": notes,
        "backend": "audioset",
    }


def scale_audioset_intensity(score: float, event_type: EventKind) -> float:
    """Spread low AST laughter probabilities into a usable 0–1 intensity input."""
    if event_type == "laughter":
        return float(min(1.0, score / 0.32))
    return float(min(1.0, score / 0.75))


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
                    aggregate_ast_probs(row, self._label2id, music_gate=music_gate)
                )
        return results