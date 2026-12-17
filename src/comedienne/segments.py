"""Time-range segments for pre-analysis targeting (chapters, speaker scans)."""

from __future__ import annotations

from dataclasses import dataclass

from comedienne.signal import PrefilterRegion


@dataclass(frozen=True)
class TimeSegment:
    """Half-open-friendly interval [start_sec, end_sec] in original-video seconds."""

    start_sec: float
    end_sec: float
    label: str = ""

    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)


def clip_segment(seg: TimeSegment, start: float | None, end: float | None) -> TimeSegment | None:
    a = seg.start_sec if start is None else max(seg.start_sec, start)
    b = seg.end_sec if end is None else min(seg.end_sec, end)
    if b - a < 0.01:
        return None
    return TimeSegment(a, b, seg.label)


def intersect_segments_with_bounds(
    segments: list[TimeSegment],
    *,
    start_sec: float | None,
    end_sec: float | None,
) -> list[TimeSegment]:
    out: list[TimeSegment] = []
    for seg in segments:
        clipped = clip_segment(seg, start_sec, end_sec)
        if clipped is not None:
            out.append(clipped)
    return merge_time_segments(out, gap_sec=0.0)


def merge_time_segments(
    segments: list[TimeSegment],
    *,
    gap_sec: float,
) -> list[TimeSegment]:
    if not segments:
        return []
    sorted_s = sorted(segments, key=lambda s: (s.start_sec, s.end_sec))
    out: list[TimeSegment] = [sorted_s[0]]
    for seg in sorted_s[1:]:
        last = out[-1]
        if seg.start_sec <= last.end_sec + gap_sec:
            if last.label == seg.label:
                label = last.label
            else:
                label = f"{last.label}+{seg.label}".strip("+")
            out[-1] = TimeSegment(
                last.start_sec,
                max(last.end_sec, seg.end_sec),
                label,
            )
        else:
            out.append(seg)
    return out


def segments_to_prefilter_regions(
    segments: list[TimeSegment],
    *,
    time_offset: float,
) -> list[PrefilterRegion]:
    """Convert absolute-video segments to slice-relative prefilter regions."""
    regions: list[PrefilterRegion] = []
    for seg in segments:
        rs = seg.start_sec - time_offset
        re = seg.end_sec - time_offset
        if re > rs:
            regions.append(PrefilterRegion(rs, re))
    return regions


def intersect_prefilter_regions(
    a: list[PrefilterRegion],
    b: list[PrefilterRegion],
) -> list[PrefilterRegion]:
    """Pairwise intersection of two region lists."""
    if not a or not b:
        return []
    out: list[PrefilterRegion] = []
    for ra in a:
        for rb in b:
            s = max(ra.start_sec, rb.start_sec)
            e = min(ra.end_sec, rb.end_sec)
            if e > s:
                out.append(PrefilterRegion(s, e))
    return merge_prefilter_regions(out, gap_sec=0.0)


def merge_prefilter_regions(
    regions: list[PrefilterRegion],
    *,
    gap_sec: float,
) -> list[PrefilterRegion]:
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


def total_segment_duration(segments: list[TimeSegment]) -> float:
    return sum(s.duration_sec() for s in segments)


def segments_span(segments: list[TimeSegment]) -> tuple[float, float] | None:
    if not segments:
        return None
    return min(s.start_sec for s in segments), max(s.end_sec for s in segments)


def segments_to_json(segments: list[TimeSegment]) -> list[dict]:
    return [
        {
            "start_sec": round(s.start_sec, 2),
            "end_sec": round(s.end_sec, 2),
            "duration_sec": round(s.duration_sec(), 2),
            "label": s.label,
        }
        for s in segments
    ]