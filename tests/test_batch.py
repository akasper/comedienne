from __future__ import annotations

import json
from unittest.mock import patch

from comedienne.batch import (
    iter_batch_sources,
    load_completed_sources,
    parse_batch_input_file,
    resolve_batch_sources,
    run_batch,
)
from comedienne.cache import AnalysisCache
from comedienne.config import AnalyzeParams


def test_parse_batch_input_file(tmp_path):
    p = tmp_path / "list.txt"
    p.write_text("# comment\n\nhttps://a.example/v1\n\nlocal.wav\n")
    assert parse_batch_input_file(p) == ["https://a.example/v1", "local.wav"]


def test_load_completed_sources(tmp_path):
    out = tmp_path / "out.jsonl"
    out.write_text(
        json.dumps({"source": "https://done", "ok": True, "result": {}}) + "\n"
        + json.dumps({"source": "https://fail", "ok": False, "error": "x"}) + "\n"
    )
    done = load_completed_sources(out)
    assert "https://done" in done
    assert "https://fail" not in done


def test_iter_batch_resume(tmp_path):
    manifest = tmp_path / "m.txt"
    manifest.write_text("https://a\nhttps://b\n")
    out = tmp_path / "r.jsonl"
    out.write_text(json.dumps({"source": "https://a", "ok": True, "result": {}}) + "\n")
    pending = list(iter_batch_sources(str(manifest), resume=True, output_path=out))
    assert pending == ["https://b"]


def test_run_batch_writes_jsonl(tmp_path):
    manifest = tmp_path / "m.txt"
    manifest.write_text("file:///x\n")
    out = tmp_path / "results.jsonl"
    fake = {"events": [], "schema_version": "1.0"}

    with patch("comedienne.batch.analyze_source", return_value=fake):
        summary = run_batch(
            str(manifest),
            output_path=out,
            params=AnalyzeParams(),
            model="m",
            backend="audioset",
            ollama_host="http://localhost:11434",
            cache=AnalysisCache(tmp_path / "c", enabled=False),
        )
    lines = out.read_text().strip().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["ok"] is True
    assert summary["ok"] == 1


def test_resolve_batch_local_file(tmp_path):
    p = tmp_path / "urls.txt"
    p.write_text("https://x\n")
    assert resolve_batch_sources(str(p)) == ["https://x"]