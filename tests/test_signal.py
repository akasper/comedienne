from __future__ import annotations

import numpy as np

from comedienne.signal import (
    combine_intensity,
    compute_envelope,
    loudness_intensity_component,
    prefilter_candidate_regions,
    refine_event_bounds,
    relative_db_at,
    windows_for_analysis,
)


def test_loudness_and_intensity():
    assert loudness_intensity_component(0) == 0.0
    assert loudness_intensity_component(12) == 1.0
    mid = combine_intensity(0.8, 6.0, 4.0)
    assert 0.0 <= mid <= 1.0


def test_prefilter_finds_burst(tmp_wav):
    from comedienne.signal import compute_envelope_from_wav

    env = compute_envelope_from_wav(tmp_wav)
    regions = prefilter_candidate_regions(env)
    assert regions
    assert any(r.start_sec <= 1.2 and r.end_sec >= 1.5 for r in regions)


def test_windows_respect_regions():
    from comedienne.signal import PrefilterRegion

    regions = [PrefilterRegion(10, 30)]
    wins = windows_for_analysis(60, 10, 5, regions, None, None)
    assert wins
    assert all(w[0] >= 10 for w in wins)
    assert all(w[1] <= 30 or w[0] >= 10 for w in wins)


def test_refine_bounds(tmp_wav):
    from comedienne.signal import compute_envelope_from_wav

    env = compute_envelope_from_wav(tmp_wav)
    rs, re = refine_event_bounds(env, 0.5, 2.5)
    assert rs < re
    assert relative_db_at(env, rs, re) >= 0


def test_compute_envelope_silence():
    sr = 16000
    samples = np.zeros(sr * 2, dtype=np.float32)
    env = compute_envelope(samples, sr)
    assert env.n_frames > 0
    assert env.baseline_dbfs < -40