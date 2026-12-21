from __future__ import annotations

from comedienne.segments import (
    TimeSegment,
    intersect_segments_with_bounds,
    merge_time_segments,
    segments_to_prefilter_regions,
    total_segment_duration,
)
from comedienne.signal import PrefilterRegion
from comedienne.speaker import parse_time_range, parse_timestamp


def test_merge_time_segments_merges_small_gaps():
    segments = [
        TimeSegment(0.0, 10.0),
        TimeSegment(12.0, 20.0),
    ]
    merged = merge_time_segments(segments, gap_sec=5.0)
    assert len(merged) == 1
    assert merged[0].start_sec == 0.0
    assert merged[0].end_sec == 20.0


def test_intersect_segments_with_bounds():
    segs = [TimeSegment(50.0, 100.0), TimeSegment(200.0, 260.0)]
    out = intersect_segments_with_bounds(segs, start_sec=80.0, end_sec=210.0)
    assert len(out) == 2
    assert out[0].start_sec == 80.0
    assert out[1].end_sec == 210.0


def test_segments_to_prefilter_regions_offset():
    segs = [TimeSegment(100.0, 130.0)]
    regions = segments_to_prefilter_regions(segs, time_offset=100.0)
    assert regions == [PrefilterRegion(0.0, 30.0)]


def test_parse_timestamp_formats():
    assert parse_timestamp("90") == 90.0
    assert parse_timestamp("1:30") == 90.0
    assert parse_timestamp("1:00:30") == 3630.0
    assert parse_time_range("45:00-45:30") == (2700.0, 2730.0)


def test_total_segment_duration():
    segs = [TimeSegment(0, 10), TimeSegment(20, 25)]
    assert total_segment_duration(segs) == 15.0