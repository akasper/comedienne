"""OS-aware install hints for comedienne doctor."""

from __future__ import annotations

import platform
import shutil
from typing import Any


def _platform_family() -> str:
    sys = platform.system().lower()
    if sys == "darwin":
        return "macos"
    if sys == "windows":
        return "windows"
    return "linux"


def hint_for_binary(name: str) -> dict[str, Any]:
    family = _platform_family()
    hints: list[str] = []
    if name == "ffmpeg":
        if family == "macos":
            hints.append("brew install ffmpeg")
        elif family == "windows":
            hints.append("winget install Gyan.FFmpeg")
        else:
            hints.append("sudo apt update && sudo apt install -y ffmpeg")
    elif name == "yt-dlp":
        if family == "macos":
            hints.append("brew install yt-dlp")
        elif family == "windows":
            hints.append("winget install yt-dlp.yt-dlp")
        else:
            hints.append("sudo apt install -y yt-dlp  # or: pip install -U yt-dlp")
    hints.append("uv tool install 'comedienne[speaker]'  # optional sherpa-onnx speaker scanning")
    return {"binary": name, "install_hints": hints}


def enrich_doctor_checks(checks: dict[str, Any]) -> dict[str, Any]:
    """Add install_hints when optional/required tools are missing."""
    mapping = {
        "yt_dlp": "yt-dlp",
        "ffmpeg": "ffmpeg",
    }
    for key, binary in mapping.items():
        block = checks.get(key)
        if block and not block.get("ok"):
            block["install_hints"] = hint_for_binary(binary)["install_hints"]

    audioset = checks.get("audioset")
    if audioset and not audioset.get("ok"):
        audioset["install_hints"] = [
            "uv pip install torch transformers soundfile",
            "uv tool install comedienne",
        ]

    speaker_ok = shutil.which("sherpa-onnx")  # placeholder — import-based
    del speaker_ok
    try:
        import sherpa_onnx  # noqa: F401
    except ImportError:
        checks.setdefault("sherpa_onnx", {"ok": False, "detail": "optional speaker extra"})
        checks["sherpa_onnx"]["install_hints"] = [
            "uv tool install 'comedienne[speaker]'",
            "pip install 'comedienne[speaker]'",
        ]
    else:
        checks.setdefault("sherpa_onnx", {"ok": True, "detail": "optional speaker extra"})

    return checks