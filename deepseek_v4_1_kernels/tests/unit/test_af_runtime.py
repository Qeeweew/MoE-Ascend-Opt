"""Shared runtime ownership and resolution of immutable artifact paths."""

from types import SimpleNamespace

from deepseek_v4_1_kernels.runtime import ascendflow as calls


def test_default_runtime_is_shared_and_closed_at_exit(monkeypatch):
    created, cleanup = [], []

    class Runtime:
        def __init__(self):
            created.append(self)

        def close(self):
            pass

    monkeypatch.setattr(calls, "TorchRuntime", Runtime)
    monkeypatch.setattr(calls.atexit, "register", cleanup.append)
    calls.default_runtime.cache_clear()
    try:
        first = calls.default_runtime()
        assert calls.default_runtime() is first
        assert created == [first]
        assert cleanup == [first.close]
    finally:
        calls.default_runtime.cache_clear()


def test_explicit_runtime_loads_resolved_version(tmp_path):
    old, new, alias = (tmp_path / name for name in ("old.so", "new.so", "selected.so"))
    old.touch()
    new.touch()
    alias.symlink_to(old)
    runtime = SimpleNamespace(kernel=lambda library, entry: (library, entry))
    first = calls.load_kernel(runtime, alias, "example")
    alias.unlink()
    alias.symlink_to(new)
    assert first == (old, "example")
    assert calls.load_kernel(runtime, alias, "example") == (new, "example")
