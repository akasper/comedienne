from comedienne.config import AnalyzeParams, default_model, resolve_backend


def test_resolve_backend_auto():
    assert resolve_backend("auto", "d1-omni:600m") == "audioset"
    assert resolve_backend("systemone", "d1-omni:600m") == "systemone"
    assert resolve_backend("chat", "d1-omni:600m") == "chat"
    assert resolve_backend("audioset", "d1-omni:600m") == "audioset"


def test_default_model_audioset():
    assert "ast" in default_model().lower()


def test_prefilter_default_off():
    assert AnalyzeParams().use_prefilter is False