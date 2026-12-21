from __future__ import annotations

from unittest.mock import patch

from comedienne.analyze import analyze_source
from comedienne.cache import AnalysisCache
from comedienne.config import AnalyzeParams
from comedienne.signal import write_synthetic_tone_wav


def test_no_audio_cache_removes_normalized_wav(tmp_path):
    duration = 3.0
    wav_path = tmp_path / "src.wav"
    write_synthetic_tone_wav(wav_path, duration_sec=duration)

    cache_root = tmp_path / "cache"
    cache = AnalysisCache(
        cache_root,
        enabled=True,
        keep_audio_cache=False,
        keep_raw_cache=False,
    )
    params = AnalyzeParams(window_sec=1.0, hop_sec=1.0, min_confidence=0.99)

    zero = {
        "laughter_score": 0.0,
        "applause_score": 0.0,
        "laughter_confidence": 0.0,
        "applause_confidence": 0.0,
        "music_prob": 0.0,
        "speech_prob": 0.0,
        "notes": "",
    }

    with patch("comedienne.analyze.AudioSetClassifier") as cls:
        inst = cls.return_value
        inst.torch_device = "cpu"
        inst.classify_windows.side_effect = lambda _p, windows, **_k: [zero] * len(windows)
        analyze_source(
            str(wav_path),
            model="MIT/ast-finetuned-audioset-10-10-0.4593",
            backend="audioset",
            params=params,
            cache=cache,
            keep_audio_cache=False,
        )

    audio_dir = cache_root / "audio"
    if audio_dir.is_dir():
        wav_files = list(audio_dir.glob("*.wav"))
        assert len(wav_files) == 0
    assert not cache._ephemeral_audio