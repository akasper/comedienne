from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from comedienne.config import AnalyzeParams
from comedienne.segments import TimeSegment
from comedienne.signal import SAMPLE_RATE, write_synthetic_tone_wav
from comedienne.speaker import load_reference_embedding, parse_speaker_ref_inputs
from comedienne.targeting import TargetingPlan, apply_speaker_targeting


def test_parse_speaker_ref_local_file(tmp_path):
    ref = tmp_path / "voice.wav"
    write_synthetic_tone_wav(ref, duration_sec=2.0)
    spec = parse_speaker_ref_inputs(str(ref), None)
    assert spec.ref_path == ref.resolve()
    assert spec.ref_range is None
    assert spec.needs_source_media is False


def test_parse_speaker_ref_range_needs_media():
    spec = parse_speaker_ref_inputs(None, "10-20")
    assert spec.ref_path is None
    assert spec.ref_range == (10.0, 20.0)
    assert spec.needs_source_media is True


def test_load_reference_from_local_file_without_source_media(tmp_path):
    ref = tmp_path / "ref.wav"
    write_synthetic_tone_wav(ref, duration_sec=3.0)
    extractor = MagicMock()
    emb = np.array([1.0, 0.0, 0.5])
    with patch("comedienne.speaker.compute_embedding", return_value=emb):
        out = load_reference_embedding(
            speaker_ref_path=ref,
            speaker_ref_range=None,
            source_media_path=None,
            normalized_wav_path=None,
            extractor=extractor,
        )
    assert np.allclose(out, emb)


def test_load_reference_range_from_normalized_wav_with_offset(tmp_path):
    wav = tmp_path / "norm.wav"
    write_synthetic_tone_wav(wav, duration_sec=60.0)
    extractor = MagicMock()
    emb = np.array([0.2, 0.8])
    captured: list[np.ndarray] = []

    def fake_compute(_ext, samples, _sr):
        captured.append(samples.copy())
        return emb

    with patch("comedienne.speaker.compute_embedding", side_effect=fake_compute):
        out = load_reference_embedding(
            speaker_ref_path=None,
            speaker_ref_range=(25.0, 30.0),
            source_media_path=None,
            normalized_wav_path=wav,
            time_offset=20.0,
            extractor=extractor,
        )
    assert np.allclose(out, emb)
    sr = SAMPLE_RATE
    assert len(captured) == 1
    assert len(captured[0]) == int(5.0 * sr)


def test_load_reference_range_outside_normalized_slice_raises(tmp_path):
    wav = tmp_path / "norm.wav"
    write_synthetic_tone_wav(wav, duration_sec=10.0)
    extractor = MagicMock()
    with pytest.raises(RuntimeError, match="falls outside"):
        load_reference_embedding(
            speaker_ref_path=None,
            speaker_ref_range=(0.0, 5.0),
            source_media_path=None,
            normalized_wav_path=wav,
            time_offset=20.0,
            extractor=extractor,
        )


def test_apply_speaker_targeting_local_ref_without_source_media(tmp_path):
    norm = tmp_path / "video_norm.wav"
    ref = tmp_path / "speaker.wav"
    write_synthetic_tone_wav(norm, duration_sec=30.0)
    write_synthetic_tone_wav(ref, duration_sec=2.0)

    plan = TargetingPlan(
        normalize_start=None,
        normalize_end=None,
        time_offset=0.0,
        target_segments_absolute=[TimeSegment(0.0, 30.0, "full")],
        chapter_segments_absolute=[],
        speaker_segments_absolute=[],
        metadata={},
        source_media_path=tmp_path / "deleted_raw.webm",
    )
    params = AnalyzeParams(speaker_ref=str(ref))

    fake_segments = [TimeSegment(5.0, 15.0, "speaker")]
    with patch(
        "comedienne.speaker.speaker_regions_or_raise",
        return_value=(fake_segments, {"speaker_matched_segments": 1}),
    ) as mock_scan:
        updated = apply_speaker_targeting(
            plan,
            params,
            wav_path=norm,
            cache_root=tmp_path / "cache",
        )

    mock_scan.assert_called_once()
    call_kw = mock_scan.call_args.kwargs
    assert call_kw["source_media_path"] is None
    assert updated.speaker_segments_absolute == fake_segments


def test_apply_speaker_targeting_ref_range_uses_normalized_when_raw_gone(tmp_path):
    norm = tmp_path / "norm.wav"
    write_synthetic_tone_wav(norm, duration_sec=40.0)
    plan = TargetingPlan(
        normalize_start=10.0,
        normalize_end=50.0,
        time_offset=10.0,
        target_segments_absolute=[TimeSegment(10.0, 50.0, "full")],
        chapter_segments_absolute=[],
        speaker_segments_absolute=[],
        metadata={},
        source_media_path=None,
    )
    params = AnalyzeParams(speaker_ref_range="15-20")

    ref_emb = np.ones(8)
    with (
        patch("comedienne.speaker.speaker_model_path", return_value=tmp_path / "m.onnx"),
        patch("comedienne.speaker.create_extractor", return_value=MagicMock()),
        patch("comedienne.speaker.compute_embedding", return_value=ref_emb),
        patch(
            "comedienne.speaker.scan_speaker_segments",
            return_value=[TimeSegment(12.0, 25.0, "speaker")],
        ),
    ):
        updated = apply_speaker_targeting(
            plan,
            params,
            wav_path=norm,
            cache_root=tmp_path / "cache",
        )

    assert updated.speaker_segments_absolute