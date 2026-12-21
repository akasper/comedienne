from __future__ import annotations

import json
from unittest.mock import patch

import httpx
import numpy as np
import respx
from typer.testing import CliRunner

from comedienne.analyze import analyze_source
from comedienne.cache import AnalysisCache
from comedienne.cli import app
from comedienne.config import AnalyzeParams


@respx.mock
def test_analyze_local_with_mock_ollama(tmp_wav, tmp_path):
    host = "http://127.0.0.1:9"
    ver = httpx.Response(200, json={"version": "0.40.13"})
    respx.get(f"{host}/api/version").mock(return_value=ver)

    chat_response = {
        "laughter_score": 0.9,
        "applause_score": 0.0,
        "laughter_present": True,
        "applause_present": False,
        "notes": "congregation laughter",
    }

    def chat_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"message": {"content": json.dumps(chat_response)}},
        )

    respx.post(f"{host}/api/chat").mock(side_effect=chat_handler)

    cache = AnalysisCache(tmp_path / "cache")
    params = AnalyzeParams(
        window_sec=1.0,
        hop_sec=1.0,
        min_confidence=0.5,
        use_prefilter=False,
        start_sec=0,
        end_sec=3,
    )
    with patch("comedienne.analyze.read_wav_segment", return_value=b"RIFFfake"):
        doc = analyze_source(
            str(tmp_wav),
            model="gemma4:e2b",
            backend="chat",
            ollama_host=host,
            params=params,
            cache=cache,
        )
    assert doc["schema_version"] == "1.0"
    assert doc["backend"] == "chat"
    assert doc["stats"]["total_windows"] >= 2
    # Resume: second run should not require new HTTP if cache warm
    calls_before = len(respx.calls)
    with patch("comedienne.analyze.read_wav_segment", return_value=b"RIFFfake"):
        doc2 = analyze_source(
            str(tmp_wav),
            model="gemma4:e2b",
            backend="chat",
            ollama_host=host,
            params=params,
            cache=cache,
        )
    assert doc2["events"] == doc["events"]
    assert len(respx.calls) == calls_before


@respx.mock
def test_cli_models_json():
    host = "http://localhost:11434"
    respx.get(f"{host}/api/tags").mock(
        return_value=httpx.Response(
            200,
            json={
                "models": [
                    {"name": "gemma4:e2b", "size": 123},
                    {"name": "lfm3:latest", "size": 50},
                ]
            },
        )
    )
    runner = CliRunner()
    result = runner.invoke(app, ["models", "--ollama-host", host])
    assert result.exit_code == 0
    output = result.stdout + result.stderr
    assert "lfm3:latest" in output
    assert output.count("yes") == 1


@respx.mock
def test_analyze_slice_timestamps(tmp_path):
    host = "http://127.0.0.1:9"
    ver = httpx.Response(200, json={"version": "0.40.23"})
    respx.get(f"{host}/api/version").mock(return_value=ver)
    respx.post(f"{host}/v1/systemone").mock(
        return_value=httpx.Response(
            200,
            json={"answers": {"laughter": {"noul": 0.95}, "applause": {"noul": 0.0}}},
        )
    )
    from scipy.io import wavfile

    from comedienne.signal import SAMPLE_RATE

    duration = 120.0
    n = int(duration * SAMPLE_RATE)
    samples = np.zeros(n, dtype=np.float32)
    burst_at = 102.0
    b0 = int(burst_at * SAMPLE_RATE)
    b1 = int((burst_at + 1.0) * SAMPLE_RATE)
    t = np.linspace(0, 1.0, b1 - b0, endpoint=False)
    samples[b0:b1] = 0.3 * np.sin(2 * np.pi * 440 * t)
    wav_path = tmp_path / "slice_me.wav"
    wavfile.write(wav_path, SAMPLE_RATE, (samples * 32767).astype(np.int16))

    cache = AnalysisCache(tmp_path / "cache")
    params = AnalyzeParams(
        window_sec=1.0,
        hop_sec=1.0,
        min_confidence=0.5,
        use_prefilter=False,
        start_sec=100.0,
        end_sec=103.0,
    )
    with patch("comedienne.analyze.read_wav_segment", return_value=b"RIFFfake"):
        doc = analyze_source(
            str(wav_path),
            model="d1-omni:600m",
            backend="systemone",
            ollama_host=host,
            params=params,
            cache=cache,
        )
    if doc["events"]:
        assert all(ev["start_sec"] >= 100.0 for ev in doc["events"])
        assert all(ev["end_sec"] <= 103.0 for ev in doc["events"])


@respx.mock
def test_self_test_mocked():
    host = "http://ollama.local"
    ver = httpx.Response(200, json={"version": "0.40.13"})
    respx.get(f"{host}/api/version").mock(return_value=ver)
    respx.post(f"{host}/api/chat").mock(
        return_value=httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "laughter_score": 0.1,
                            "applause_score": 0.1,
                            "laughter_present": False,
                            "applause_present": False,
                        }
                    )
                }
            },
        )
    )
    from comedienne.self_test import run_self_test

    report = run_self_test(model="gemma4:e2b", ollama_host=host, backend="chat")
    assert "ollama_audio" in report["checks"]