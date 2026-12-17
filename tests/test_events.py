from __future__ import annotations

import numpy as np

from comedienne.events import WindowHit, merge_window_hits
from comedienne.signal import compute_envelope


def _envelope():
    sr = 16000
    n = sr * 5
    samples = np.zeros(n, dtype=np.float32)
    samples[int(sr * 2) : int(sr * 3)] = 0.2
    return compute_envelope(samples, sr)


def test_merge_adjacent_laughter():
    env = _envelope()
    hits = [
        WindowHit("laughter", 2.0, 5.0, 0.9, 0.85, "ha"),
        WindowHit("laughter", 5.5, 8.0, 0.8, 0.8, ""),
    ]
    events = merge_window_hits(hits, env, merge_gap_sec=2.0, min_confidence=0.5)
    laughter = [e for e in events if e["type"] == "laughter"]
    assert len(laughter) == 1
    assert laughter[0]["intensity"] > 0


def test_min_confidence_filters():
    env = _envelope()
    hits = [WindowHit("applause", 1.0, 2.0, 0.2, 0.2, "")]
    events = merge_window_hits(hits, env, min_confidence=0.5)
    assert events == []