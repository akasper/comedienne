"""Target-speaker scanning via sherpa-onnx speaker embeddings (optional extra)."""

from __future__ import annotations

import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from comedienne.segments import TimeSegment, merge_time_segments, segments_to_json
from comedienne.signal import load_mono_wav

SPEAKER_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/wespeaker_en_voxceleb_resnet34.onnx"
)
SPEAKER_MODEL_FILENAME = "wespeaker_en_voxceleb_resnet34.onnx"
DEFAULT_SPEAKER_THRESHOLD = 0.55
DEFAULT_SPEAKER_PAD_LEADING = 2.0
DEFAULT_SPEAKER_PAD_TRAILING = 15.0
DEFAULT_SPEAKER_STRIDE = 7.5
DEFAULT_SPEAKER_WINDOW = 5.0


class SpeakerScanUnavailableError(RuntimeError):
    """Raised when speaker scanning is requested but dependencies are missing."""


def require_sherpa_onnx():
    try:
        import sherpa_onnx  # noqa: F401
    except ImportError as e:
        raise SpeakerScanUnavailableError(
            "Speaker scanning requires the optional extra: "
            "pip install 'comedienne[speaker]' (sherpa-onnx CPU embeddings)."
        ) from e
    return sherpa_onnx


def speaker_model_path(cache_root: Path) -> Path:
    dest_dir = cache_root / "models" / "speaker"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / SPEAKER_MODEL_FILENAME
    if not dest.is_file():
        tmp = dest.with_suffix(".part")
        urllib.request.urlretrieve(SPEAKER_MODEL_URL, tmp)  # noqa: S310
        tmp.replace(dest)
    return dest


def parse_timestamp(value: str) -> float:
    """Parse seconds, MM:SS, or HH:MM:SS."""
    value = value.strip()
    if re.fullmatch(r"\d+(\.\d+)?", value):
        return float(value)
    parts = value.split(":")
    if not 1 < len(parts) <= 3:
        raise ValueError(f"Invalid timestamp: {value}")
    nums = [float(p) for p in parts]
    if len(parts) == 2:
        return nums[0] * 60 + nums[1]
    return nums[0] * 3600 + nums[1] * 60 + nums[2]


def parse_time_range(spec: str) -> tuple[float, float]:
    """Parse '45:00-45:30' or '2700-2730'."""
    if "-" not in spec:
        raise ValueError(f"Expected start-end range: {spec}")
    a, b = spec.split("-", 1)
    start = parse_timestamp(a.strip())
    end = parse_timestamp(b.strip())
    if end <= start:
        raise ValueError(f"Invalid range (end <= start): {spec}")
    return start, end


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 0 or nb <= 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def create_extractor(model_path: Path):
    sherpa_onnx = require_sherpa_onnx()
    config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(model_path),
        num_threads=1,
        debug=False,
        provider="cpu",
    )
    if not config.validate():
        raise RuntimeError(f"Invalid sherpa-onnx speaker config for {model_path}")
    return sherpa_onnx.SpeakerEmbeddingExtractor(config)


def compute_embedding(
    extractor,
    samples: np.ndarray,
    sample_rate: int,
) -> np.ndarray:
    stream = extractor.create_stream()
    waveform = np.ascontiguousarray(samples.astype(np.float32))
    stream.accept_waveform(sample_rate=sample_rate, waveform=waveform)
    stream.input_finished()
    if not extractor.is_ready(stream):
        raise RuntimeError("Speaker embedding stream not ready (audio too short?)")
    return np.array(extractor.compute(stream))


@dataclass(frozen=True)
class SpeakerRefSpec:
    ref_path: Path | None
    ref_range: tuple[float, float] | None
    needs_source_media: bool


def parse_speaker_ref_inputs(
    speaker_ref: str | None,
    speaker_ref_range: str | None,
) -> SpeakerRefSpec:
    """Resolve CLI/MCP speaker reference into a local file and/or timestamp range."""
    if speaker_ref_range:
        return SpeakerRefSpec(None, parse_time_range(speaker_ref_range), True)
    if not speaker_ref:
        raise ValueError("speaker_ref or speaker_ref_range is required")
    p = Path(speaker_ref)
    if p.is_file():
        return SpeakerRefSpec(p.resolve(), None, False)
    if "-" in speaker_ref and not p.exists():
        return SpeakerRefSpec(None, parse_time_range(speaker_ref), True)
    raise FileNotFoundError(f"speaker reference not found: {speaker_ref}")


def load_reference_embedding(
    *,
    speaker_ref_path: Path | None,
    speaker_ref_range: tuple[float, float] | None,
    source_media_path: Path | None,
    normalized_wav_path: Path | None = None,
    time_offset: float = 0.0,
    extractor,
) -> np.ndarray:
    import tempfile

    from comedienne.ingest import normalize_audio

    if speaker_ref_path is not None:
        samples, sr = load_mono_wav(speaker_ref_path.resolve())
        return compute_embedding(extractor, samples, sr)

    if speaker_ref_range is None:
        raise ValueError("speaker_ref or speaker_ref_range is required")

    start, end = speaker_ref_range

    if source_media_path is not None and source_media_path.is_file():
        work = Path(tempfile.mkdtemp(prefix="comedienne-ref-"))
        try:
            ref_wav = work / "ref.wav"
            normalize_audio(source_media_path, ref_wav, start_sec=start, end_sec=end)
            samples, sr = load_mono_wav(ref_wav)
            return compute_embedding(extractor, samples, sr)
        finally:
            import shutil
            from contextlib import suppress

            with suppress(OSError):
                shutil.rmtree(work)

    if normalized_wav_path is not None and normalized_wav_path.is_file():
        rel_start = start - time_offset
        rel_end = end - time_offset
        samples, sr = load_mono_wav(normalized_wav_path)
        duration = len(samples) / sr
        if rel_start < -1e-3 or rel_end > duration + 1e-3:
            raise RuntimeError(
                f"Speaker reference range {start:.2f}-{end:.2f}s falls outside the "
                f"normalized audio on disk (slice offset {time_offset:.2f}s, "
                f"duration {duration:.2f}s). Re-run without --no-raw-cache, widen "
                f"--start/--end, or use --speaker-ref with a local audio file."
            )
        i0 = int(max(0.0, rel_start) * sr)
        i1 = int(min(duration, rel_end) * sr)
        chunk = samples[i0:i1]
        if len(chunk) < int(0.5 * sr):
            raise RuntimeError(
                "Speaker reference range is too short in the normalized audio slice."
            )
        return compute_embedding(extractor, chunk, sr)

    raise RuntimeError(
        "Speaker reference from video timestamps requires access to the source media "
        "file or a normalized 16 kHz WAV that contains the requested range "
        "(e.g. omit --no-raw-cache for that download)."
    )


def scan_speaker_segments(
    wav_path: Path,
    *,
    reference: np.ndarray,
    extractor,
    scan_regions_absolute: list[TimeSegment],
    time_offset: float,
    threshold: float = DEFAULT_SPEAKER_THRESHOLD,
    pad_leading: float = DEFAULT_SPEAKER_PAD_LEADING,
    pad_trailing: float = DEFAULT_SPEAKER_PAD_TRAILING,
    stride_sec: float = DEFAULT_SPEAKER_STRIDE,
    window_sec: float = DEFAULT_SPEAKER_WINDOW,
) -> list[TimeSegment]:
    """Scan normalized WAV and return matched segments in original-video seconds."""
    samples, sr = load_mono_wav(wav_path)
    duration = len(samples) / sr
    hits: list[TimeSegment] = []

    for region in scan_regions_absolute:
        rs_rel = max(0.0, region.start_sec - time_offset)
        re_rel = min(duration, region.end_sec - time_offset)
        t = rs_rel
        while t + 0.5 < re_rel:
            w_end = min(t + window_sec, re_rel)
            i0 = int(t * sr)
            i1 = int(w_end * sr)
            chunk = samples[i0:i1]
            if len(chunk) < int(0.5 * sr):
                break
            emb = compute_embedding(extractor, chunk, sr)
            if cosine_similarity(reference, emb) >= threshold:
                hits.append(
                    TimeSegment(
                        max(0.0, t + time_offset - pad_leading),
                        min(region.end_sec, w_end + time_offset + pad_trailing),
                        "speaker",
                    )
                )
            t += stride_sec

    merged = merge_time_segments(hits, gap_sec=pad_leading + pad_trailing)
    # Clip to scan regions with padding allowance
    clipped: list[TimeSegment] = []
    for seg in merged:
        for region in scan_regions_absolute:
            a = max(seg.start_sec, region.start_sec - pad_leading)
            b = min(seg.end_sec, region.end_sec + pad_trailing)
            if b > a:
                clipped.append(TimeSegment(a, b, "speaker"))
    return merge_time_segments(clipped, gap_sec=0.0)


def speaker_regions_or_raise(
    wav_path: Path,
    *,
    source_media_path: Path | None,
    speaker_ref: str | None,
    speaker_ref_range: str | None,
    scan_regions_absolute: list[TimeSegment],
    time_offset: float,
    cache_root: Path,
    threshold: float,
    pad_leading: float,
    pad_trailing: float,
    stride_sec: float,
) -> tuple[list[TimeSegment], dict]:
    model = speaker_model_path(cache_root)
    extractor = create_extractor(model)
    ref_spec = parse_speaker_ref_inputs(speaker_ref, speaker_ref_range)
    media = source_media_path if source_media_path and source_media_path.is_file() else None

    reference = load_reference_embedding(
        speaker_ref_path=ref_spec.ref_path,
        speaker_ref_range=ref_spec.ref_range,
        source_media_path=media,
        normalized_wav_path=wav_path,
        time_offset=time_offset,
        extractor=extractor,
    )
    segments = scan_speaker_segments(
        wav_path,
        reference=reference,
        extractor=extractor,
        scan_regions_absolute=scan_regions_absolute,
        time_offset=time_offset,
        threshold=threshold,
        pad_leading=pad_leading,
        pad_trailing=pad_trailing,
        stride_sec=stride_sec,
    )
    meta = {
        "speaker_scan_threshold": threshold,
        "speaker_matched_segments": len(segments),
        "speaker_matched_segments_detail": segments_to_json(segments),
    }
    return segments, meta

