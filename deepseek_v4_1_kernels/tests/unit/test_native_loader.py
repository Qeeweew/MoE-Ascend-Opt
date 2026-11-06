"""Torch registrations are process-global; reject duplicate versions safely."""

from types import SimpleNamespace

import pytest

from deepseek_v4_1_kernels.runtime import native


def test_loader_pins_one_resolved_version(tmp_path, monkeypatch):
    old, new, alias = (tmp_path / name for name in ("old.so", "new.so", "selected.so"))
    old.touch()
    new.touch()
    alias.symlink_to(old)
    loads = []
    ops = SimpleNamespace(abi=lambda: 15)
    monkeypatch.setattr(native, "_loaded_path", None)
    monkeypatch.setattr(native.torch.ops, "load_library", loads.append)
    monkeypatch.setattr(native.torch.ops, "dsv41", ops)
    assert native.load_library(alias) is ops
    assert native.load_library(alias) is ops
    alias.unlink()
    alias.symlink_to(new)
    assert native.load_library() is ops
    with pytest.raises(RuntimeError, match="restart"):
        native.load_library(alias)
    assert loads == [str(old)]


def test_failed_load_does_not_publish_a_version(tmp_path, monkeypatch):
    library = tmp_path / "invalid.so"
    library.touch()
    monkeypatch.setattr(native, "_loaded_path", None)

    def fail(path):
        raise OSError("load failed")

    monkeypatch.setattr(native.torch.ops, "load_library", fail)
    with pytest.raises(OSError, match="load failed"):
        native.load_library(library)
    assert native._loaded_path is None


@pytest.mark.parametrize("abi", [12, 13, 14])
def test_obsolete_native_abi_is_rejected(tmp_path, monkeypatch, abi):
    library = tmp_path / f"abi{abi}.so"
    library.touch()
    monkeypatch.setattr(native, "_loaded_path", None)
    monkeypatch.setattr(native.torch.ops, "load_library", lambda path: None)
    monkeypatch.setattr(native.torch.ops, "dsv41", SimpleNamespace(abi=lambda: abi))
    with pytest.raises(RuntimeError, match="incompatible.*rebuild"):
        native.load_library(library)
    assert native._loaded_path is None
