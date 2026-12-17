"""HTTP client for Ollama APIs."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import httpx

from comedienne.config import default_ollama_host

DEFAULT_TIMEOUT = 300.0
CONNECT_TIMEOUT = 10.0

# Ollama 0.40+ /v1/systemone: questions map keyed by id; answers use answers[key]["noul"].
SYSTEMONE_QUESTIONS: dict[str, dict[str, Any]] = {
    "laughter": {
        "type": "noul",
        "instructions": (
            "Listen for audience laughter in this clip from a live talk, sermon, or comedy set."
        ),
        "criteria": {
            "true": "The clip contains audible audience laughter.",
            "false": "There is no audience laughter (speech, silence, or music only).",
        },
    },
    "applause": {
        "type": "noul",
        "instructions": "Listen for audience applause or clapping in this clip.",
        "criteria": {
            "true": "The clip contains audience applause or sustained clapping.",
            "false": "There is no applause (speech, laughter without clapping, or silence).",
        },
    },
}


class OllamaClient:
    def __init__(self, host: str | None = None, timeout: float = DEFAULT_TIMEOUT) -> None:
        self.host = (host or default_ollama_host()).rstrip("/")
        self._timeout = httpx.Timeout(timeout, connect=CONNECT_TIMEOUT)

    def tags(self) -> dict[str, Any]:
        with httpx.Client(timeout=self._timeout) as client:
            r = client.get(f"{self.host}/api/tags")
            r.raise_for_status()
            return r.json()

    def version(self) -> str:
        with httpx.Client(timeout=self._timeout) as client:
            r = client.get(f"{self.host}/api/version")
            r.raise_for_status()
            data = r.json()
            return str(data.get("version", ""))

    def chat_classify_window(
        self,
        model: str,
        wav_bytes: bytes,
        *,
        retries: int = 2,
    ) -> dict[str, Any]:
        b64 = base64.b64encode(wav_bytes).decode("ascii")
        schema = {
            "type": "object",
            "properties": {
                "laughter_score": {"type": "number"},
                "applause_score": {"type": "number"},
                "laughter_present": {"type": "boolean"},
                "applause_present": {"type": "boolean"},
                "notes": {"type": "string"},
            },
            "required": [
                "laughter_score",
                "applause_score",
                "laughter_present",
                "applause_present",
            ],
        }
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Listen to this audio clip from a live talk or sermon. "
                        "Estimate audience laughter and applause. "
                        "Scores are calibrated probabilities/intensities from 0.0 to 1.0."
                    ),
                    "images": [b64],
                }
            ],
            "stream": False,
            "format": schema,
            "options": {"temperature": 0},
        }
        last_err: Exception | None = None
        for _ in range(retries + 1):
            try:
                with httpx.Client(timeout=self._timeout) as client:
                    r = client.post(f"{self.host}/api/chat", json=payload)
                    r.raise_for_status()
                    data = r.json()
                msg = data.get("message") or {}
                content = msg.get("content") or ""
                if isinstance(content, dict):
                    return _normalize_chat_result(content)
                import json

                parsed = json.loads(content)
                return _normalize_chat_result(parsed)
            except (httpx.HTTPError, ValueError, KeyError) as e:
                last_err = e
        raise RuntimeError(f"Ollama chat failed after retries: {last_err}")

    def systemone_classify_window(
        self,
        model: str,
        wav_bytes: bytes,
        *,
        retries: int = 2,
    ) -> dict[str, Any]:
        b64 = base64.b64encode(wav_bytes).decode("ascii")
        payload = {
            "model": model,
            "images": [b64],
            "questions": SYSTEMONE_QUESTIONS,
        }
        last_err: Exception | None = None
        for _ in range(retries + 1):
            try:
                with httpx.Client(timeout=self._timeout) as client:
                    r = client.post(f"{self.host}/v1/systemone", json=payload)
                    r.raise_for_status()
                    data = r.json()
                return _normalize_systemone_result(data)
            except (httpx.HTTPError, ValueError, KeyError) as e:
                last_err = e
        raise RuntimeError(f"Ollama systemone failed after retries: {last_err}")


def read_wav_segment(path: Path, start_sec: float, end_sec: float) -> bytes:
    """Extract WAV bytes for [start_sec, end_sec) using ffmpeg (re-encode small clip)."""
    import subprocess
    import tempfile

    tmp = Path(tempfile.mktemp(suffix=".wav"))
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        str(start_sec),
        "-i",
        str(path),
        "-t",
        str(max(0.1, end_sec - start_sec)),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-sample_fmt",
        "s16",
        "-f",
        "wav",
        str(tmp),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    data = tmp.read_bytes()
    tmp.unlink(missing_ok=True)
    return data


def _normalize_chat_result(raw: dict[str, Any]) -> dict[str, Any]:
    def clip01(v: Any) -> float:
        try:
            return float(max(0.0, min(1.0, float(v))))
        except (TypeError, ValueError):
            return 0.0

    laugh_s = clip01(raw.get("laughter_score", 0))
    app_s = clip01(raw.get("applause_score", 0))
    laugh_p = bool(raw.get("laughter_present", laugh_s >= 0.5))
    app_p = bool(raw.get("applause_present", app_s >= 0.5))
    return {
        "laughter_score": laugh_s,
        "applause_score": app_s,
        "laughter_confidence": laugh_s if laugh_p else laugh_s * 0.5,
        "applause_confidence": app_s if app_p else app_s * 0.5,
        "laughter_present": laugh_p,
        "applause_present": app_p,
        "notes": str(raw.get("notes", "")),
    }


def _systemone_answer_probability(answer: Any) -> float | None:
    if isinstance(answer, dict):
        if "noul" in answer:
            return float(answer["noul"])
        if "probability" in answer:
            return float(answer["probability"])
        return None
    try:
        return float(answer)
    except (TypeError, ValueError):
        return None


def _normalize_systemone_result(data: dict[str, Any]) -> dict[str, Any]:
    answers = data.get("answers") or data.get("results")
    probs: dict[str, float] = {}
    if isinstance(answers, dict):
        for k, v in answers.items():
            p = _systemone_answer_probability(v)
            if p is not None:
                probs[str(k)] = p
    elif isinstance(answers, list):
        for item in answers:
            if not isinstance(item, dict):
                continue
            qid = item.get("id") or item.get("question_id")
            if not qid:
                continue
            val = _systemone_answer_probability(item) or item.get(
                "score",
                item.get("value"),
            )
            if val is not None:
                probs[str(qid)] = float(val)
    if "laughter" not in probs or "applause" not in probs:
        raise KeyError("systemone response missing laughter or applause probabilities")
    laugh_s = max(0.0, min(1.0, probs["laughter"]))
    app_s = max(0.0, min(1.0, probs["applause"]))
    return {
        "laughter_score": laugh_s,
        "applause_score": app_s,
        "laughter_confidence": laugh_s,
        "applause_confidence": app_s,
        "laughter_present": laugh_s >= 0.5,
        "applause_present": app_s >= 0.5,
        "notes": "",
    }


def is_audio_capable_model(name: str) -> bool:
    """True when Ollama model is known to accept audio (systemone or multimodal chat)."""
    from comedienne.config import KNOWN_AUDIO_MODELS

    if not name:
        return False
    lower = name.lower()
    if lower in KNOWN_AUDIO_MODELS or name in KNOWN_AUDIO_MODELS:
        return True
    base = lower.split(":")[0]
    if base in {"lfm3", "lfm2"}:
        return False
    audio_bases = (
        "d1-omni",
        "lfm3-omni",
        "lfm3-audio",
        "gemma4",
        "qwen2.5-omni",
    )
    return any(base == prefix or base.startswith(prefix + "-") for prefix in audio_bases)


def list_installed_models(client: OllamaClient | None = None) -> list[dict[str, Any]]:
    client = client or OllamaClient()
    data = client.tags()
    models = []

    for m in data.get("models") or []:
        name = m.get("name") or m.get("model") or ""
        audio_capable = is_audio_capable_model(name)
        models.append(
            {
                "name": name,
                "size": m.get("size"),
                "modified_at": m.get("modified_at"),
                "audio_capable": audio_capable,
            }
        )
    return models