from __future__ import annotations

from unittest.mock import patch

import numpy as np

from comedienne.config import AnalyzeParams
from comedienne.ingest import VideoInfo
from comedienne.segments import TimeSegment
from comedienne.signal import SAMPLE_RATE, compute_envelope
from comedienne.targeting import regions_for_analysis, resolve_targeting


def test_resolve_targeting_chapter_only_narrows_normalize():
    params = AnalyzeParams(chapter_patterns=["sermon"])
    info = VideoInfo("u", "id", "t", "", 600.0, "youtube")
    ch_segments = [TimeSegment(120.0, 420.0, "Sermon")]

    with patch(
        "comedienne.targeting.resolve_chapter_segments",
        return_value=(info, [], ch_segments, {}),
    ):
        plan = resolve_targeting("https://youtu.be/x", params)

    assert plan.normalize_start == 120.0
    assert plan.normalize_end == 420.0
    assert plan.time_offset == 120.0


def test_regions_for_analysis_stats():
    params = AnalyzeParams(chapter_patterns=["sermon"])

    from comedienne.targeting import TargetingPlan

    plan = TargetingPlan(
        normalize_start=0.0,
        normalize_end=600.0,
        time_offset=0.0,
        target_segments_absolute=[TimeSegment(0, 100), TimeSegment(200, 250)],
        chapter_segments_absolute=[],
        speaker_segments_absolute=[],
        metadata={"full_duration_sec": 600.0},
        source_media_path=None,
    )
    samples = np.zeros(int(10 * SAMPLE_RATE), dtype=np.float32)
    env = compute_envelope(samples, SAMPLE_RATE)
    regions, stats = regions_for_analysis(env, plan, params)
    assert regions is not None
    assert stats["targeting"]["analyzed_duration_sec"] == 150.0
    assert stats["targeting"]["skipped_pct"] == 75.0