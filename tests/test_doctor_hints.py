from __future__ import annotations

from unittest.mock import patch

from comedienne.install_hints import enrich_doctor_checks, hint_for_binary
from comedienne.self_test import run_doctor


def test_hint_for_binary_ffmpeg():
    hints = hint_for_binary("ffmpeg")["install_hints"]
    assert any("ffmpeg" in h.lower() for h in hints)


def test_enrich_adds_hints_when_missing():
    checks = {"ffmpeg": {"ok": False, "detail": "missing"}}
    enrich_doctor_checks(checks)
    assert "install_hints" in checks["ffmpeg"]


def test_run_doctor_includes_sherpa_key():
    with (
        patch("comedienne.self_test.check_yt_dlp", return_value=(True, "ok")),
        patch("comedienne.self_test.check_ffmpeg", return_value=(True, "ok")),
        patch(
            "comedienne.self_test.AudioSetClassifier.check_environment",
            return_value={"ok": True, "device": "cpu"},
        ),
    ):
        report = run_doctor(backend="audioset")
    assert "sherpa_onnx" in report["checks"]