from comedienne.config import AnalyzeParams, default_model, resolve_backend


def test_resolve_backend_auto():
    assert resolve_backend("auto", "d1-omni:600m") == "systemone"
    assert resolve_backend("auto", "gemma4:e2b") == "chat"
    assert resolve_backend("chat", "d1-omni:600m") == "chat"


def test_default_model():
    assert default_model() == "d1-omni:600m"


def test_prefilter_default_off():
    assert AnalyzeParams().use_prefilter is False