"""Benchmark orchestration is explicit and fail-closed; these tests are CPU-only."""

import argparse
import hashlib
import json
import subprocess
import sys

import pytest

from deepseek_v4_1_kernels.benchmarks import __main__ as driver


@pytest.fixture
def arguments(tmp_path):
    publication = tmp_path / "publication"
    publication.mkdir()
    library = publication / "libdsv41_kernels.so"
    library.write_bytes(b"immutable-test-artifact")
    manifest = dict(library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
                    kernel_signature="device-source-signature", kernel_source_root="/source-snapshot")
    (publication / "manifest.json").write_text(json.dumps(manifest))
    case = tmp_path / "case.json"
    case.write_text(json.dumps(dict(op="fixture")))
    return argparse.Namespace(library=library, case=case, factory="package.case:create",
                              output=tmp_path / "capture", samples=4, warmup=2,
                              aic_metrics="PipeUtilization", dry_run=False, physical=6, seed=24)


def test_dry_run_does_not_launch_or_create_artifacts(arguments, monkeypatch, capsys):
    def reject(*args, **kwargs):
        pytest.fail("dry-run must not launch any process")
    monkeypatch.setattr(subprocess, "run", reject)
    arguments.dry_run = True
    driver.run(arguments)
    assert not arguments.output.exists()
    command = capsys.readouterr().out
    assert "--task-time=on" in command and "--aicpu=on" in command
    assert "msprof op" not in command


def test_msprof_success_without_a_valid_plan_is_failure(arguments, monkeypatch):
    def successful_process(command, *, env, **kwargs):
        assert env["ASCEND_RT_VISIBLE_DEVICES"] == "6"
        assert env["ASCEND_DEVICE_ID"] == "0"
        assert env["TASK_QUEUE_ENABLE"] == "0"
        return subprocess.CompletedProcess(command, 0)
    monkeypatch.setattr(subprocess, "run", successful_process)
    with pytest.raises(FileNotFoundError):
        driver.run(arguments)
    status = json.loads((arguments.output / "status.json").read_text())
    assert status["status"] == "failed"
    assert not (arguments.output / "summary.json").exists()
    with pytest.raises(FileExistsError):
        driver.run(arguments)


def test_library_and_manifest_must_agree(arguments):
    arguments.library.write_bytes(b"overwritten")
    with pytest.raises(ValueError, match="differs from its publication"):
        driver.run(arguments)
    assert not arguments.output.exists()


def test_process_failure_preserves_request_and_error(arguments, monkeypatch):
    def failing_process(command, **kwargs):
        raise subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(subprocess, "run", failing_process)
    with pytest.raises(subprocess.CalledProcessError):
        driver.run(arguments)
    assert (arguments.output / "request.json").exists()
    assert json.loads((arguments.output / "status.json").read_text())["status"] == "failed"


def test_historical_operator_interface_records_source_changes(tmp_path):
    root = tmp_path / "snapshot"
    (root / "ops").mkdir(parents=True)
    source = root / "ops" / "example.py"
    source.write_text("ABI = 1\n")
    before = driver.operator_python_identity(root)
    assert before["root"] == str(root.resolve())
    assert before["files"] == {"ops/example.py": hashlib.sha256(source.read_bytes()).hexdigest()}
    source.write_text("ABI = 2\n")
    assert driver.operator_python_identity(root) != before
    assert driver.operator_python_identity(None) is None


def test_complete_snapshot_selects_runtime_but_retains_shared_collector(tmp_path):
    root = tmp_path / "snapshot"
    (root / "ops").mkdir(parents=True)
    (root / "runtime").mkdir()
    (root / "runtime" / "native.py").write_text("IDENTITY = 'HEAD ABI'\n")
    code = """
from deepseek_v4_1_kernels.benchmarks.implementation import python_identity, select
select(python_identity(__import__('sys').argv[1]))
from deepseek_v4_1_kernels.runtime.native import IDENTITY
from deepseek_v4_1_kernels.benchmarks.capture import collect
from deepseek_v4_1_kernels.tests.references.w8a8 import quantize_group
assert IDENTITY == 'HEAD ABI'
assert callable(collect) and callable(quantize_group)
"""
    subprocess.run([sys.executable, "-c", code, str(root)], check=True)


def test_explicit_head_aot_publication(arguments, tmp_path):
    manifest = tmp_path / "head-manifest.json"
    manifest.write_text(json.dumps(dict(schema=3, library=str(arguments.library),
        library_sha256=hashlib.sha256(arguments.library.read_bytes()).hexdigest())))
    identity = driver.artifact_identity(arguments.library, aot_manifest=manifest)
    assert identity["aot_manifest"] == str(manifest)
    assert "kernel_signature" not in identity
    with pytest.raises(ValueError, match="DeepJIT source"):
        (arguments.library.parent / "manifest.json").write_text(manifest.read_text())
        driver.artifact_identity(arguments.library)
