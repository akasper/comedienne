from __future__ import annotations

from comedienne.benchmark import (
    LabeledEvent,
    _match_events,
    _prf,
    intensity_errors,
    load_manifest,
)


def test_prf():
    m = _prf(2, 1, 1)
    assert m["precision"] == 0.6667
    assert m["recall"] == 0.6667


def test_match_events():
    pred = [{"type": "laughter", "start_sec": 2, "end_sec": 5, "intensity": 0.7}]
    labs = [LabeledEvent("laughter", 2.5, 4.5, 0.75)]
    pairs, fp, fn = _match_events(pred, labs, etype="laughter")
    assert len(pairs) == 1
    assert not fp and not fn


def test_intensity_mae():
    pred = {"intensity": 0.6}
    lab = LabeledEvent("laughter", 0, 1, 0.8)
    err = intensity_errors([(pred, lab)])
    assert err["mae"] == 0.2


def test_load_manifest(tmp_path):
    p = tmp_path / "m.json"
    p.write_text(
        '{"items":[{"source":"x.wav","labels":[{"type":"laughter","start_sec":0,"end_sec":1}]}]}'
    )
    items = load_manifest(p)
    assert items[0].source == "x.wav"