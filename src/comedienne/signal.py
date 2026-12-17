"""Signal processing: RMS envelope, spectral flatness, pre-filter, intensity."""

from __future__ import annotations

import math
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile

FRAME_MS = 100
SAMPLE_RATE = 16_000


@dataclass
class AudioEnvelope:
    """Per-frame loudness and flatness at FRAME_MS resolution."""

    sample_rate: int
    frame_sec: float
    rms_dbfs: np.ndarray
    spectral_flatness: np.ndarray
    baseline_dbfs: float

    @property
    def n_frames(self) -> int:
        return len(self.rms_dbfs)

    def duration_sec(self) -> float:
        return self.n_frames * self.frame_sec


def load_mono_wav(path: Path) -> tuple[np.ndarray, int]:
    sr, data = wavfile.read(path)
    if data.dtype == np.int16:
        samples = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        samples = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        samples = (data.astype(np.float32) - 128) / 128.0
    else:
        samples = data.astype(np.float32)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    return samples, int(sr)


def _frame_rms_dbfs(frames: np.ndarray) -> np.ndarray:
    eps = 1e-12
    rms = np.sqrt(np.mean(frames**2, axis=1) + eps)
    return 20.0 * np.log10(rms + eps)


def _spectral_flatness(frames: np.ndarray) -> np.ndarray:
    """Higher flatness ≈ more noise-like (applause, crowd)."""
    n = frames.shape[1]
    window = np.hanning(n)
    flatness = np.zeros(frames.shape[0], dtype=np.float64)
    eps = 1e-12
    for i, frame in enumerate(frames):
        spec = np.abs(np.fft.rfft(frame * window)) + eps
        geo = np.exp(np.mean(np.log(spec)))
        arith = np.mean(spec)
        flatness[i] = float(geo / arith)
    return flatness


def compute_envelope(
    samples: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    frame_ms: int = FRAME_MS,
) -> AudioEnvelope:
    frame_len = int(sample_rate * frame_ms / 1000)
    if len(samples) < frame_len:
        pad = frame_len - len(samples)
        samples = np.pad(samples, (0, pad))
    n_frames = len(samples) // frame_len
    trimmed = samples[: n_frames * frame_len]
    frames = trimmed.reshape(n_frames, frame_len)
    rms_db = _frame_rms_dbfs(frames)
    flat = _spectral_flatness(frames)
    # Baseline: lower quartile of non-silent frames (speaking / ambient).
    active = rms_db > (np.max(rms_db) - 50)
    pool = rms_db[active] if active.any() else rms_db
    baseline = float(np.percentile(pool, 25))
    return AudioEnvelope(
        sample_rate=sample_rate,
        frame_sec=frame_ms / 1000.0,
        rms_dbfs=rms_db,
        spectral_flatness=flat,
        baseline_dbfs=baseline,
    )


def compute_envelope_from_wav(path: Path) -> AudioEnvelope:
    samples, sr = load_mono_wav(path)
    return compute_envelope(samples, sr)


def relative_db_at(envelope: AudioEnvelope, start_sec: float, end_sec: float) -> float:
    i0 = max(0, int(start_sec / envelope.frame_sec))
    i1 = min(envelope.n_frames, int(math.ceil(end_sec / envelope.frame_sec)))
    if i1 <= i0:
        return 0.0
    seg = envelope.rms_dbfs[i0:i1]
    peak = float(np.max(seg))
    return peak - envelope.baseline_dbfs


def loudness_intensity_component(relative_db: float, scale_db: float = 12.0) -> float:
    """Map dB above baseline to 0–1 (sigmoid-ish clamp)."""
    x = relative_db / max(scale_db, 1.0)
    return float(np.clip(x, 0.0, 1.0))


def duration_intensity_component(duration_sec: float, max_sec: float = 8.0) -> float:
    return float(np.clip(duration_sec / max_sec, 0.0, 1.0))


def combine_intensity(
    model_score: float,
    relative_db: float,
    duration_sec: float,
    weights: dict[str, float] | None = None,
) -> float:
    w = weights or {"model": 0.55, "loudness": 0.35, "duration": 0.10}
    total_w = sum(w.values()) or 1.0
    loud = loudness_intensity_component(relative_db)
    dur = duration_intensity_component(duration_sec)
    raw = (
        w.get("model", 0.55) * model_score
        + w.get("loudness", 0.35) * loud
        + w.get("duration", 0.10) * dur
    ) / total_w
    return float(np.clip(raw, 0.0, 1.0))


@dataclass
class PrefilterRegion:
    start_sec: float
    end_sec: float


def prefilter_candidate_regions(
    envelope: AudioEnvelope,
    *,
    db_above_baseline: float = 8.0,
    min_flatness: float = 0.18,
    burst_db_above_baseline: float = 5.0,
    min_region_sec: float = 0.5,
    pad_sec: float = 1.5,
) -> list[PrefilterRegion]:
    """
    Crowd-reaction candidates: clear level bursts or broadband noise (applause).

    Tuned to skip steady speech; enable with ``--prefilter`` when using slow chat models.
    Fast ``systemone`` models (e.g. ``d1-omni:600m``) usually run full windows with
    ``use_prefilter`` off (the default).
    """
    rms = envelope.rms_dbfs
    flat = envelope.spectral_flatness
    ft = envelope.frame_sec
    thr_db = envelope.baseline_dbfs + db_above_baseline
    burst_thr = envelope.baseline_dbfs + burst_db_above_baseline
    # Loud peak (laughter spike) OR noise-like broadband energy well above ambient.
    candidate = (rms >= thr_db) | ((rms >= burst_thr) & (flat >= min_flatness))
    regions: list[PrefilterRegion] = []
    in_run = False
    run_start = 0
    for i, flag in enumerate(candidate):
        if flag and not in_run:
            in_run = True
            run_start = i
        elif not flag and in_run:
            in_run = False
            s = run_start * ft
            e = i * ft
            if e - s >= min_region_sec:
                regions.append(PrefilterRegion(max(0, s - pad_sec), e + pad_sec))
    if in_run:
        e = len(candidate) * ft
        s = run_start * ft
        if e - s >= min_region_sec:
            regions.append(PrefilterRegion(max(0, s - pad_sec), e + pad_sec))
    if not regions:
        # Fallback: entire file (e.g. very quiet capture).
        return [PrefilterRegion(0.0, envelope.duration_sec())]
    return _merge_regions(regions, gap_sec=0.5)


def _merge_regions(regions: list[PrefilterRegion], gap_sec: float) -> list[PrefilterRegion]:
    if not regions:
        return []
    sorted_r = sorted(regions, key=lambda r: r.start_sec)
    out: list[PrefilterRegion] = [sorted_r[0]]
    for r in sorted_r[1:]:
        last = out[-1]
        if r.start_sec <= last.end_sec + gap_sec:
            out[-1] = PrefilterRegion(last.start_sec, max(last.end_sec, r.end_sec))
        else:
            out.append(r)
    return out


def windows_for_analysis(
    duration_sec: float,
    window_sec: float,
    hop_sec: float,
    regions: list[PrefilterRegion] | None,
    start_sec: float | None,
    end_sec: float | None,
) -> list[tuple[float, float]]:
    """Generate (start, end) windows, optionally clipped to prefilter regions."""
    t0 = start_sec if start_sec is not None else 0.0
    t1 = end_sec if end_sec is not None else duration_sec
    t1 = min(t1, duration_sec)
    if t0 >= t1:
        return []

    def iter_range(a: float, b: float) -> list[tuple[float, float]]:
        wins: list[tuple[float, float]] = []
        t = a
        while t < b:
            w_end = min(t + window_sec, b)
            if w_end - t >= 0.25:
                wins.append((t, w_end))
            t += hop_sec
            if w_end >= b:
                break
        return wins

    if regions is None:
        return iter_range(t0, t1)

    wins: list[tuple[float, float]] = []
    for reg in regions:
        a = max(t0, reg.start_sec)
        b = min(t1, reg.end_sec)
        if a < b:
            wins.extend(iter_range(a, b))
    # Deduplicate overlapping window starts.
    seen: set[tuple[float, float]] = set()
    unique: list[tuple[float, float]] = []
    for w in sorted(wins, key=lambda x: x[0]):
        key = (round(w[0], 2), round(w[1], 2))
        if key not in seen:
            seen.add(key)
            unique.append(w)
    return unique


def refine_event_bounds(
    envelope: AudioEnvelope,
    start_sec: float,
    end_sec: float,
    *,
    margin_db: float = 3.0,
) -> tuple[float, float]:
    """Tighten bounds using RMS envelope (~±1 s accuracy)."""
    thr = envelope.baseline_dbfs + margin_db
    i0 = int(start_sec / envelope.frame_sec)
    i1 = int(end_sec / envelope.frame_sec)
    i0 = max(0, min(i0, envelope.n_frames - 1))
    i1 = max(i0 + 1, min(i1, envelope.n_frames))
    seg = envelope.rms_dbfs[i0:i1]
    above = seg >= thr
    if not above.any():
        return start_sec, end_sec
    rel = np.where(above)[0]
    rs = (i0 + int(rel[0])) * envelope.frame_sec
    re = (i0 + int(rel[-1]) + 1) * envelope.frame_sec
    return float(rs), float(min(re, envelope.duration_sec()))


def write_synthetic_tone_wav(
    path: Path,
    *,
    duration_sec: float = 0.5,
    freq_hz: float = 440.0,
    sample_rate: int = SAMPLE_RATE,
    amplitude: float = 0.3,
) -> None:
    """Create a simple sine WAV for self-test."""
    n = int(duration_sec * sample_rate)
    t = np.linspace(0, duration_sec, n, endpoint=False)
    samples = (amplitude * np.sin(2 * np.pi * freq_hz * t) * 32767).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())