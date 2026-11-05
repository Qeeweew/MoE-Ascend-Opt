"""Exercise CMake dependency tracking and transactional library publication."""

import json
import shutil
import subprocess

import pytest
from deepseek_v4_1_kernels.builders import native as build


@pytest.fixture
def project(tmp_path, monkeypatch):
    if shutil.which("cmake") is None or shutil.which("g++") is None:
        pytest.skip("CMake and a host C++ compiler are required")
    native = tmp_path / "native"
    native.mkdir()
    (native / "value.h").write_text("#define VALUE 7\n")
    (native / "example.cpp").write_text(
        '#include "value.h"\nextern "C" int value() { return VALUE; }\n'
    )
    (tmp_path / "CMakeLists.txt").write_text("""cmake_minimum_required(VERSION 3.22)
project(publication_test LANGUAGES CXX)
foreach(component IN LISTS DSV41_COMPONENTS)
  list(APPEND sources "native/${component}.cpp")
endforeach()
add_library(dsv41_kernels SHARED ${sources})
target_compile_definitions(dsv41_kernels PRIVATE
  DSV41_MXFP4_FP16_SCALES=$<BOOL:${DSV41_MXFP4_FP16_SCALES}>)
""")
    probe = tmp_path / "probe.cpp"
    probe.write_text("""#include <dlfcn.h>
#include <cstdio>
int main(int argc, char **argv) {
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) return 1;
    auto value = reinterpret_cast<int (*)()>(dlsym(lib, argv[2]));
    if (!value) return 2;
    printf("%d", value());
    return 0;
}
""")
    subprocess.run(
        ["g++", str(probe), "-ldl", "-o", str(tmp_path / "probe")], check=True
    )
    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setattr(build, "COMPONENTS", ("example", "second", "duplicate"))
    return native, tmp_path / "build", tmp_path / "probe"


def value(probe, library, symbol="value"):
    return int(subprocess.check_output([str(probe), str(library), symbol], text=True))


def test_incremental_header_rebuild_and_immutable_publication(project):
    native, output, probe = project
    build.build_native(output, components=["example"])
    first = (output / build.LIBRARY).resolve()
    target = output / "cmake" / build.LIBRARY
    initial_mtime = target.stat().st_mtime_ns
    build.build_native(output, components=["example"])
    assert target.stat().st_mtime_ns == initial_mtime
    assert (output / build.LIBRARY).resolve() == first
    (native / "value.h").write_text("#define VALUE 19\n")
    build.build_native(output, components=["example"])
    current = (output / build.LIBRARY).resolve()
    assert current != first and first.is_file()
    assert value(probe, first) == 7 and value(probe, current) == 19


def test_partial_build_refreshes_other_header_dependents(project):
    native, output, probe = project
    (native / "second.cpp").write_text(
        '#include "value.h"\nextern "C" int second() { return VALUE + 1; }\n'
    )
    build.build_native(output, components=["example", "second"])
    (native / "value.h").write_text("#define VALUE 23\n")
    build.build_native(output, components=["second"])
    current = (output / build.LIBRARY).resolve()
    assert value(probe, current) == 23 and value(probe, current, "second") == 24
    assert json.loads((output / "manifest.json").read_text())["components"] == [
        "example",
        "second",
    ]


def test_reference_feature_is_explicit_and_resets_cached_cmake_option(project):
    native, output, probe = project
    (native / "example.cpp").write_text(
        'extern "C" int value() { return DSV41_MXFP4_FP16_SCALES; }\n'
    )
    libraries = []
    for enabled in (False, True, False):
        # The last build omits the option, checking the default against a
        # previously enabled CMake cache and published manifest.
        kwargs = {"mxfp4_fp16_scales": True} if enabled else {}
        build.build_native(output, components=["example"], **kwargs)
        library = (output / build.LIBRARY).resolve()
        libraries.append(library)
        assert value(probe, library) == int(enabled)
        manifest = json.loads((output / "manifest.json").read_text())
        assert manifest["features"]["mxfp4_fp16_scales"] == enabled
    assert libraries[0] != libraries[1]
    assert value(probe, libraries[1]) == 1
    assert value(probe, libraries[0]) == 0


@pytest.mark.parametrize("failure", ["compile", "link"])
def test_failure_preserves_published_library_and_manifest(project, failure):
    native, output, probe = project
    build.build_native(output, components=["example"])
    previous = (output / build.LIBRARY).resolve()
    manifest = (output / "manifest.json").read_bytes()
    if failure == "compile":
        (native / "example.cpp").write_text("invalid C++\n")
        selection = ["example"]
    else:
        (native / "duplicate.cpp").write_text('extern "C" int value() { return 99; }\n')
        selection = ["duplicate"]
    with pytest.raises(RuntimeError, match="build failed"):
        build.build_native(output, components=selection)
    assert (output / build.LIBRARY).resolve() == previous
    assert (output / "manifest.json").read_bytes() == manifest
    assert value(probe, previous) == 7
    assert (output / "build.log").read_text()
