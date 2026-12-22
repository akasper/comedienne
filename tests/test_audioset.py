from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from scipy.io import wavfile

from comedienne.analyze import analyze_source
from comedienne.audioset.backend import (
    aggregate_ast_probs,
    scale_audioset_intensity,
)
from comedienne.cache import AnalysisCache
from comedienne.config import (
    AUDIOSET_MIN_APPLAUSE,
    AUDIOSET_MIN_LAUGHTER,
    AnalyzeParams,
    apply_backend_timing_defaults,
)
from comedienne.signal import SAMPLE_RATE


def test_aggregate_ast_probs_laughter_family():
    label2id = {
        "Laughter": 0,
        "Giggle": 1,
        "Applause": 2,
        "Music": 3,
        "Speech": 4,
    }
    probs = np.zeros(len(label2id))
    probs[label2id["Giggle"]] = 0.18
    probs[label2id["Applause"]] = 0.12
    probs[label2id["Music"]] = 0.05
    probs[label2id["Speech"]] = 0.6
    out = aggregate_ast_probs(probs, label2id, music_gate=0.35)
    assert out["laughter_score"] == pytest.approx(0.18)
    assert out["applause_score"] == pytest.approx(0.12)
    assert out["music_prob"] == pytest.approx(0.05)


def test_music_gate_zeros_scores():
    label2id = {"Laughter": 0, "Applause": 1, "Music": 2}
    probs = np.array([0.9, 0.4, 0.55])
    out = aggregate_ast_probs(probs, label2id, music_gate=0.35)
    assert out["music_gated"] is True
    assert out["laughter_score"] == 0.0
    assert out["applause_score"] == 0.0


def test_music_gate_preserves_music_when_requested():
    label2id = {"Laughter": 0, "Applause": 1, "Music": 2}
    probs = np.array([0.9, 0.4, 0.55])
    out = aggregate_ast_probs(
        probs,
        label2id,
        music_gate=0.35,
        active_events=("music", "laughter"),
    )
    assert out["music_score"] == pytest.approx(0.55)
    assert out["laughter_score"] == 0.0


def test_scale_audioset_intensity_spreads_low_laugh_scores():
    assert scale_audioset_intensity(0.16, "laughter") > 0.4
    assert scale_audioset_intensity(0.5, "applause") > 0.5


def test_apply_backend_audioset_defaults():
    params = AnalyzeParams()
    apply_backend_timing_defaults(
        params,
        "audioset",
        window=None,
        hop=None,
        min_confidence=None,
        min_applause_confidence=None,
    )
    assert params.window_sec == 6.0
    assert params.hop_sec == 2.0
    assert params.min_confidence == AUDIOSET_MIN_LAUGHTER
    assert params.min_applause_confidence == AUDIOSET_MIN_APPLAUSE


def test_analyze_audioset_preserves_slice_timestamps(tmp_path):
    duration = 40.0
    n = int(duration * SAMPLE_RATE)
    samples = np.zeros(n, dtype=np.float32)
    wav_path = tmp_path / "clip.wav"
    wavfile.write(wav_path, SAMPLE_RATE, (samples * 32767).astype(np.int16))

    params = AnalyzeParams(
        window_sec=2.0,
        hop_sec=2.0,
        min_confidence=0.05,
        min_applause_confidence=0.05,
        start_sec=10.0,
        end_sec=20.0,
    )
    one = {
        "laughter_score": 0.2,
        "applause_score": 0.0,
        "laughter_confidence": 0.2,
        "applause_confidence": 0.0,
        "music_prob": 0.01,
        "speech_prob": 0.5,
        "notes": "",
    }

    classifier = MagicMock()
    classifier.torch_device = "cpu"

    def _batch(_path, windows, **_kw):
        return [one.copy() for _ in windows]

    classifier.classify_windows.side_effect = _batch

    cache = AnalysisCache(tmp_path / "cache", keep_audio_cache=True)
    with patch("comedienne.analyze.AudioSetClassifier", return_value=classifier):
        doc = analyze_source(
            str(wav_path),
            model="MIT/ast-finetuned-audioset-10-10-0.4593",
            backend="audioset",
            params=params,
            cache=cache,
        )

    assert doc["backend"] == "audioset"
    assert doc["video"]["analysis_slice_sec"]["start"] == 10.0
    if doc["events"]:
        assert doc["events"][0]["start_sec"] >= 10.0