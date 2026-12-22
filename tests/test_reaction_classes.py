from __future__ import annotations

import pytest

from comedienne.config import AnalyzeParams
from comedienne.reaction_classes import (
    ReactionConfigError,
    configure_event_params,
    resolve_active_events,
    thresholds_for_events,
)


def test_default_events_preserved():
    assert resolve_active_events() == ("laughter", "applause")


def test_preset_audience():
    ev = resolve_active_events(preset="audience")
    assert "cheering" in ev
    assert ev[0] == "laughter"


def test_preset_all_reactions():
    ev = resolve_active_events(preset="all-reactions")
    assert len(ev) == 10


def test_unknown_preset_raises():
    with pytest.raises(ReactionConfigError, match="Unknown preset"):
        resolve_active_events(preset="nope")


def test_unknown_event_raises():
    with pytest.raises(ReactionConfigError, match="Unknown event"):
        resolve_active_events(events="laughter,fnord")


def test_preset_plus_events_merges():
    ev = resolve_active_events(preset="comedy", events="gasp")
    assert ev == ("laughter", "applause", "gasp")


def test_configure_event_params():
    p = AnalyzeParams()
    configure_event_params(p, preset="speech")
    assert "sigh" in p.active_events


def test_thresholds_legacy_min_confidence():
    thr = thresholds_for_events(("laughter", "applause"), min_confidence=0.42)
    assert thr["laughter"] == 0.42
    assert thr["applause"] == 0.15