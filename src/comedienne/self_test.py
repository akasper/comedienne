"""Environment and backend self-test."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Any

from comedienne.audioset.backend import AudioSetClassifier, aggregate_ast_probs
from comedienne.config import (
    AUDIOSET_MODEL_ID,
    default_model,
    resolve_backend,
)
from comedienne.ingest import check_ffmpeg, check_yt_dlp
from comedienne.install_hints import enrich_doctor_checks
from comedienne.ollama.client import OllamaClient
from comedienne.signal import write_synthetic_tone_wav

MIN_OLLAMA_VERSION = (0, 40, 13)


def _parse_version(v: str) -> tuple[int, int, int]:
    m = re.match(r"(\d+)\.(\d+)\.(\d+)", v.strip())
    if not m:
        return (0, 0, 0)
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def run_doctor(*, backend: str = "auto") -> dict[str, Any]:
    """Check core dependencies; AudioSet path does not require Ollama."""
    resolved = resolve_backend(backend, default_model())  # type: ignore[arg-type]
    checks: dict[str, Any] = {}

    ok, msg = check_yt_dlp()
    checks["yt_dlp"] = {"ok": ok, "detail": msg}

    ok, msg = check_ffmpeg()
    checks["ffmpeg"] = {"ok": ok, "detail": msg}

    ast = AudioSetClassifier()
    ast_info = ast.check_environment()
    checks["audioset"] = {
        "ok": ast_info.get("ok", False),
        "detail": ast_info,
        "model": AUDIOSET_MODEL_ID,
        "default_device": ast_info.get("device"),
    }

    checks["backend_default"] = {"ok": True, "detail": f"resolved={resolved}"}

    ollama_optional = resolved != "audioset"
    checks["ollama"] = {"ok": True, "detail": "optional (not required for audioset)"}
    if ollama_optional:
        client = OllamaClient(None)
        try:
            version = client.version()
            parsed = _parse_version(version)
            warn = None
            if parsed < MIN_OLLAMA_VERSION:
                warn = f"Ollama {version} < recommended 0.40.13"
            checks["ollama"] = {"ok": True, "detail": version, "warning": warn}
        except Exception as e:
            checks["ollama"] = {"ok": False, "detail": str(e)}

    required = ["yt_dlp", "ffmpeg", "audioset"]
    if resolved != "audioset":
        required.append("ollama")
    enrich_doctor_checks(checks)
    all_ok = all(checks[k]["ok"] for k in required if k in checks)
    return {"ok": all_ok, "checks": checks, "backend": resolved}


def run_self_test(
    *,
    model: str | None = None,
    ollama_host: str | None = None,
    backend: str = "auto",
) -> dict[str, Any]:
    model = model or default_model()
    resolved = resolve_backend(backend, model)  # type: ignore[arg-type]
    checks: dict[str, Any] = {}

    ok, msg = check_yt_dlp()
    checks["yt_dlp"] = {"ok": ok, "detail": msg}

    ok, msg = check_ffmpeg()
    checks["ffmpeg"] = {"ok": ok, "detail": msg}

    if resolved == "audioset":
        classifier = AudioSetClassifier(model_id=model)
        env = classifier.check_environment()
        checks["audioset_env"] = {"ok": env.get("ok", False), "detail": env}
        inference_ok = False
        inference_detail = ""
        try:
            import numpy as np

            label2id = {
                "Laughter": 0,
                "Applause": 1,
                "Music": 2,
                "Speech": 3,
            }
            probs = np.array([0.2, 0.1, 0.05, 0.4])
            out = aggregate_ast_probs(probs, label2id, music_gate=0.35)
            if "laughter_score" in out and "music_prob" in out:
                inference_ok = True
                inference_detail = "aggregate_ast_probs ok"
        except Exception as e:
            inference_detail = str(e)
        checks["audioset_inference"] = {
            "ok": inference_ok,
            "detail": inference_detail,
            "model": model,
            "backend": resolved,
        }
        all_ok = all(
            checks[k]["ok"]
            for k in ("yt_dlp", "ffmpeg", "audioset_env", "audioset_inference")
        )
        return {"ok": all_ok, "checks": checks}

    client = OllamaClient(ollama_host)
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
    ollama_backend = resolve_backend(backend, model)  # type: ignore[arg-type]
    try:
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "tone.wav"
            write_synthetic_tone_wav(wav, duration_sec=0.8)
            wav_bytes = wav.read_bytes()
            if ollama_backend == "systemone":
                result = client.systemone_classify_window(model, wav_bytes, retries=0)
            else:
                result = client.chat_classify_window(model, wav_bytes, retries=0)
            required = {"laughter_score", "applause_score"}
            if required.issubset(result.keys()):
                audio_ok = True
                audio_detail = f"backend={ollama_backend}, keys_ok=True"
            else:
                audio_detail = f"unexpected response keys: {list(result.keys())}"
    except Exception as e:
        audio_detail = str(e)

    checks["ollama_audio"] = {
        "ok": audio_ok,
        "detail": audio_detail,
        "model": model,
        "backend": ollama_backend,
    }

    all_ok = all(
        checks[k]["ok"]
        for k in ("yt_dlp", "ffmpeg", "ollama", "ollama_audio")
        if k in checks
    )
    return {"ok": all_ok, "checks": checks}