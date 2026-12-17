from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from comedienne.signal import SAMPLE_RATE


@pytest.fixture
def tmp_wav(tmp_path: Path) -> Path:
    """Short WAV with a loud burst in the middle (simulated reaction)."""
    duration = 3.0
    n = int(duration * SAMPLE_RATE)
    samples = np.zeros(n, dtype=np.float32)
    burst_start = int(1.0 * SAMPLE_RATE)
    burst_end = int(2.0 * SAMPLE_RATE)
    t = np.linspace(0, 1.0, burst_end - burst_start, endpoint=False)
    samples[burst_start:burst_end] = 0.25 * np.sin(2 * np.pi * 440 * t)
    path = tmp_path / "burst.wav"
    wavfile.write(path, SAMPLE_RATE, (samples * 32767).astype(np.int16))
    return path