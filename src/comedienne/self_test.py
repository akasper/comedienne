"""Environment and Ollama audio self-test."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Any

from comedienne.config import default_model, resolve_backend
from comedienne.ingest import check_ffmpeg, check_yt_dlp
from comedienne.ollama.client import OllamaClient
from comedienne.signal import write_synthetic_tone_wav

MIN_OLLAMA_VERSION = (0, 40, 13)


def _parse_version(v: str) -> tuple[int, int, int]:
    m = re.match(r"(\d+)\.(\d+)\.(\d+)", v.strip())
    if not m:
        return (0, 0, 0)
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def run_self_test(
    *,
    model: str | None = None,
    ollama_host: str | None = None,
) -> dict[str, Any]:
    model = model or default_model()
    client = OllamaClient(ollama_host)
    checks: dict[str, Any] = {}

    ok, msg = check_yt_dlp()
    checks["yt_dlp"] = {"ok": ok, "detail": msg}

    ok, msg = check_ffmpeg()
    checks["ffmpeg"] = {"ok": ok, "detail": msg}

    ollama_ok = False
    version = ""
    version_warn = None
    try:
        version = client.version()
        ollama_ok = True
        parsed = _parse_version(version)
        if parsed < MIN_OLLAMA_VERSION:
            version_warn = (
                f"Ollama {version} is older than recommended 0.40.13; "
                "chat audio via `images` field may not work."
            )
    except Exception as e:
        checks["ollama"] = {"ok": False, "detail": str(e)}
    else:
        checks["ollama"] = {
            "ok": ollama_ok,
            "detail": version,
            "warning": version_warn,
        }

    audio_ok = False
    audio_detail = ""
    backend = resolve_backend("auto", model)
    try:
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "tone.wav"
            write_synthetic_tone_wav(wav, duration_sec=0.8)
            wav_bytes = wav.read_bytes()
            if backend == "systemone":
                result = client.systemone_classify_window(model, wav_bytes, retries=0)
            else:
                result = client.chat_classify_window(model, wav_bytes, retries=0)
            # Sanity: response parsed with expected keys (audio path exercised).
            required = {"laughter_score", "applause_score"}
            if required.issubset(result.keys()):
                audio_ok = True
                audio_detail = f"backend={backend}, keys_ok=True"
            else:
                audio_detail = f"unexpected response keys: {list(result.keys())}"
    except Exception as e:
        audio_detail = str(e)

    checks["ollama_audio"] = {
        "ok": audio_ok,
        "detail": audio_detail,
        "model": model,
        "backend": backend,
    }

    all_ok = all(
        checks[k]["ok"]
        for k in ("yt_dlp", "ffmpeg", "ollama", "ollama_audio")
        if k in checks
    )
    return {"ok": all_ok, "checks": checks}