from comedienne.config import resolve_backend


def test_resolve_backend_auto():
    assert resolve_backend("auto", "d1-omni:600m") == "systemone"
    assert resolve_backend("auto", "gemma4:e2b") == "chat"
    assert resolve_backend("chat", "d1-omni:600m") == "chat"