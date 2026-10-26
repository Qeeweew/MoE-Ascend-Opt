"""Real shared-library builds verify invalidation and loaded-version isolation."""

import ctypes
import json
import shutil
from pathlib import Path

import pytest

from deepseek_v4_1_kernels.builders import native as build


@pytest.fixture
def project(tmp_path, monkeypatch):
    if shutil.which("g++") is None:
        pytest.skip("a host C++ compiler is needed")
    native = tmp_path / "native"
    native.mkdir()
    (native / "value.h").write_text("#define VALUE 7\n")
    (native / "example.cpp").write_text(
        '#include "value.h"\nextern "C" int value() { return VALUE; }\n'
    )
    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setattr(build, "COMPONENTS", {"example": "example.cpp"})
    return native, tmp_path / "build"


def record(output):
    return json.loads((output / "manifests/example.json").read_text())


def test_header_invalidation_preserves_loaded_library(project):
    native, output = project
    build.build_native(output)
    first = record(output)
    old_path = Path(first["library"])
    old = ctypes.CDLL(str(old_path))
    assert old.value() == 7
    build.build_native(output)
    cached = record(output)
    assert cached["cache_hit"]
    assert cached["library"] == first["library"]

    (native / "value.h").write_text("#define VALUE 19\n")
    build.build_native(output)
    changed = record(output)
    assert changed["input_key"] != first["input_key"]
    alias = output / "libdsv41_example.so"
    assert alias.resolve() != old_path
    assert old_path.is_file()
    assert old.value() == 7
    assert ctypes.CDLL(str(alias.resolve())).value() == 19


def test_failed_build_keeps_previous_publication(project):
    native, output = project
    build.build_native(output)
    alias = output / "libdsv41_example.so"
    previous = alias.resolve()
    (native / "example.cpp").write_text("this is not C++;\n")
    with pytest.raises(RuntimeError, match="build failed"):
        build.build_native(output)
    assert alias.resolve() == previous
    assert ctypes.CDLL(str(previous)).value() == 7
    assert (output / "example.log").read_text()
    assert not list((output / "cache").rglob("compile-*"))
