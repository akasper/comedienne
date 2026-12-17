from __future__ import annotations

import json

import httpx
import pytest
import respx

from comedienne.ollama.client import (
    SYSTEMONE_QUESTIONS,
    OllamaClient,
    _normalize_chat_result,
    _normalize_systemone_result,
    is_audio_capable_model,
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


def test_normalize_systemone_noul_dict():
    data = {
        "answers": {
            "laughter": {"noul": 0.7},
            "applause": {"noul": 0.2},
        }
    }
    out = _normalize_systemone_result(data)
    assert out["laughter_score"] == 0.7
    assert out["applause_present"] is False


def test_normalize_systemone_legacy_list():
    data = {
        "answers": [
            {"id": "laughter", "probability": 0.7},
            {"id": "applause", "probability": 0.2},
        ]
    }
    out = _normalize_systemone_result(data)
    assert out["laughter_score"] == 0.7


def test_normalize_systemone_missing_answers():
    with pytest.raises(KeyError):
        _normalize_systemone_result({"answers": {"laughter": {"noul": 0.5}}})

    with pytest.raises(KeyError):
        _normalize_systemone_result({})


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
def test_systemone_backend_call_payload_and_noul():
    host = "http://ollama.test"
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["json"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "answers": {
                    "laughter": {"noul": 0.9},
                    "applause": {"noul": 0.4},
                }
            },
        )

    respx.post(f"{host}/v1/systemone").mock(side_effect=handler)
    client = OllamaClient(host)
    out = client.systemone_classify_window("d1-omni:600m", b"WAV")
    assert out["applause_present"] is False
    assert out["laughter_score"] == 0.9
    body = captured["json"]
    assert body["model"] == "d1-omni:600m"
    assert isinstance(body["images"], list) and len(body["images"]) == 1
    assert body["questions"] == SYSTEMONE_QUESTIONS
    assert "laughter" in body["questions"]
    assert body["questions"]["laughter"]["type"] == "noul"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("lfm3:latest", False),
        ("lfm3-omni:latest", True),
        ("lfm3-audio:7b", True),
        ("d1-omni:600m", True),
        ("gemma4:e2b", True),
        ("qwen2.5-omni:7b", True),
    ],
)
def test_is_audio_capable_model(name: str, expected: bool):
    assert is_audio_capable_model(name) is expected