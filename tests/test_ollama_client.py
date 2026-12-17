from __future__ import annotations

import json

import httpx
import respx

from comedienne.ollama.client import (
    OllamaClient,
    _normalize_chat_result,
    _normalize_systemone_result,
)


def test_normalize_chat_result():
    raw = {
        "laughter_score": 1.5,
        "applause_score": -0.1,
        "laughter_present": True,
        "applause_present": False,
        "notes": "test",
    }
    out = _normalize_chat_result(raw)
    assert out["laughter_score"] == 1.0
    assert out["applause_score"] == 0.0


def test_normalize_systemone():
    data = {
        "answers": [
            {"id": "laughter", "probability": 0.7},
            {"id": "applause", "probability": 0.2},
        ]
    }
    out = _normalize_systemone_result(data)
    assert out["laughter_score"] == 0.7
    assert out["applause_present"] is False


@respx.mock
def test_chat_backend_call():
    host = "http://ollama.test"
    payload = {
        "message": {
            "content": json.dumps(
                {
                    "laughter_score": 0.6,
                    "applause_score": 0.1,
                    "laughter_present": True,
                    "applause_present": False,
                    "notes": "",
                }
            )
        }
    }
    respx.post(f"{host}/api/chat").mock(return_value=httpx.Response(200, json=payload))
    client = OllamaClient(host)
    out = client.chat_classify_window("gemma4:e2b", b"RIFF")
    assert out["laughter_score"] == 0.6


@respx.mock
def test_systemone_backend_call():
    host = "http://ollama.test"
    respx.post(f"{host}/v1/systemone").mock(
        return_value=httpx.Response(
            200,
            json={
                "answers": [
                    {"id": "laughter", "probability": 0.9},
                    {"id": "applause", "probability": 0.4},
                ]
            },
        )
    )
    client = OllamaClient(host)
    out = client.systemone_classify_window("d1-omni:600m", b"WAV")
    assert out["applause_present"] is False
    assert out["laughter_score"] == 0.9