import json

import pytest
from deepseek_v4_1_kernels.tests.support.compiler_trace import check_compiler_trace


def test_cpp_version_probes_are_distinct_from_compilation(tmp_path):
    trace = tmp_path / "execve.log"
    trace.write_text(
        '17 execve("/python", ["python", "-m", "test"], 0x0) = 0\n'
        '18 execve("/cann/bin/bisheng", ["bisheng", "--version"], 0x0) = 0\n'
        '19 execve("/cann/bin/ld.lld", ["ld.lld", "--version"], 0x0) = 0\n'
    )
    evidence = check_compiler_trace(trace)
    assert evidence["compilation_or_linking_invocations"] == 0
    assert evidence["traced_executions"] == 3
    assert len(evidence["version_probes"]) == 2


@pytest.mark.parametrize("executable,arguments", [
    ("/cann/bin/bisheng", ["-c", "kernel.asc", "-o", "kernel.o"]),
    ("/cann/bin/ld.lld", ["kernel.o", "-o", "kernel.so"]),
    ("/usr/bin/aarch64-linux-gnu-g++-13", ["-x", "c++", "-c", "input.cpp"]),
    ("/usr/bin/cc", ["-E", "input.c"]),
])
def test_cpp_compiler_and_linker_execution_fails(tmp_path, executable, arguments):
    trace = tmp_path / "execve.log"
    argv = json.dumps([executable, *arguments])
    trace.write_text(f'17 execve("{executable}", {argv}, 0x0) = 0\n')
    with pytest.raises(AssertionError, match="attempted compilation/linking"):
        check_compiler_trace(trace)


@pytest.mark.parametrize("text", ["", '17 execve("/cann/bin/bisheng", ["bisheng", ...\n'])
def test_missing_or_truncated_process_evidence_fails(tmp_path, text):
    trace = tmp_path / "execve.log"
    trace.write_text(text)
    with pytest.raises(AssertionError):
        check_compiler_trace(trace)
