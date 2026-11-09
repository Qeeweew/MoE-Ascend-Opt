"""Explicit ordinary-msprof collection; imports and --dry-run never use an NPU."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from .workload import DEFAULT_SAMPLES, DEFAULT_WARMUP, PLAN_SCHEMA, Workload


def artifact_identity(library, *, aot_manifest=None):
    """Pin the host binary and its DeepJIT source publication together."""
    library = Path(library).resolve(strict=True)
    manifest_path = Path(aot_manifest) if aot_manifest else library.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    if digest != manifest["library_sha256"]:
        raise ValueError("host library differs from its publication manifest")
    if aot_manifest:
        if manifest.get("schema") != 3 or Path(manifest["library"]).resolve() != library:
            raise ValueError("HEAD AOT schema 3 manifest must identify the exact library")
        return dict(library=str(library), library_sha256=digest,
                    aot_manifest=str(manifest_path.resolve()),
                    manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                    manifest=manifest)
    if not manifest.get("kernel_signature") or not manifest.get("kernel_source_root"):
        raise ValueError("DeepJIT source publication required")
    return dict(library=str(library), library_sha256=digest,
                manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                kernel_signature=manifest["kernel_signature"], manifest=manifest)


def operator_python_identity(root):
    """Record an explicit historical Python interface adapter, if required by its ABI."""
    if root is None:
        return None
    root = Path(root).resolve(strict=True)
    files = sorted((root / "ops").rglob("*.py"))
    if not files:
        raise ValueError("operator Python root requires an ops directory")
    return dict(root=str(root), files={str(path.relative_to(root)):
        hashlib.sha256(path.read_bytes()).hexdigest() for path in files})


def _write(path, value):
    with path.open("x") as output:
        output.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _capture(args):
    request = json.loads(args.request.read_text())
    physical = request["physical"]
    if (os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != str(physical)
            or os.environ.get("ASCEND_DEVICE_ID") != "0"
            or os.environ.get("TASK_QUEUE_ENABLE") != "0"):
        raise ValueError("capture requires explicit physical mapping and synchronous host dispatch")
    if request.get("host_cpu_affinity") is not None and sorted(os.sched_getaffinity(0)) != request["host_cpu_affinity"]:
        raise ValueError("capture CPU affinity differs from the requested placement")
    identity = artifact_identity(request["artifact"]["library"],
                                 aot_manifest=request["artifact"].get("aot_manifest"))
    if identity != request["artifact"]:
        raise ValueError("artifact changed after the benchmark was requested")
    module_name, function_name = request["factory"].split(":")
    from .implementation import select, loaded_identity, harness_identity
    if request.get("harness") != harness_identity():
        raise ValueError("benchmark fixtures/references changed after request")
    select(request.get("implementation_python"))
    import torch
    import torch_npu  # noqa: F401
    from deepseek_v4_1_kernels.runtime.native import load_library
    from .capture import collect

    torch.npu.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(request["seed"])
    load_library(Path(identity["library"]))
    adapter = request.get("operator_python")
    if adapter is not None:
        if operator_python_identity(adapter["root"]) != adapter:
            raise ValueError("historical Python interface changed after request")
        import deepseek_v4_1_kernels
        # Only operator interfaces come from the supplied snapshot. The collector,
        # independent references and task parser remain identical for both artifacts.
        import deepseek_v4_1_kernels.ops
        deepseek_v4_1_kernels.ops.__path__ = [str(Path(adapter["root"]) / "ops")]
    factory = getattr(importlib.import_module(module_name), function_name)
    workload = factory(request["case"])
    if not isinstance(workload, Workload):
        raise TypeError("factory must return benchmarks.workload.Workload")
    # Fixture transfers and preparation finish before the private sample stream.
    torch.npu.synchronize()
    stream = torch.npu.Stream()
    if args.command == "_check":
        check_graph(workload, stream)
        _write(args.request.parent / "checks.json", dict(validation="passed",
               case=request["case"], artifact=identity, implementation=loaded_identity(),
               physical=physical, seed=request["seed"],
               factory=request["factory"], harness=request["harness"],
               implementation_python=request.get("implementation_python")))
        return
    plan = collect(workload, stream, warmup=request["warmup"], samples=request["samples"])
    plan.update(schema=PLAN_SCHEMA, case=request["case"], artifact=identity,
                physical=physical, profiler_device_id=physical, seed=request["seed"],
                operator_python=request.get("operator_python"),
                implementation_python=request.get("implementation_python"),
                implementation=loaded_identity(),
                harness=request["harness"],
                host_cpu_affinity=request.get("host_cpu_affinity"))
    _write(args.request.parent / "plan.json", plan)


def check_graph(workload, stream):
    import torch
    for variant in workload.variants:
        pointers = [buffer.data_ptr() for buffer in variant.buffers]
        with torch.npu.stream(stream):
            if variant.restore:
                variant.restore()
            for stage in variant.stages:
                stage.invoke()
        stream.synchronize()
        variant.validate()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            for stage in variant.stages:
                stage.invoke()
        stream.synchronize()
        for _ in range(3):
            with torch.npu.stream(stream):
                if variant.restore:
                    variant.restore()
                graph.replay()
            stream.synchronize()
            variant.validate()
            if pointers != [buffer.data_ptr() for buffer in variant.buffers]:
                raise AssertionError("Graph buffers changed address")


def run(args):
    from .implementation import python_identity, harness_identity
    aot_manifest = getattr(args, "aot_manifest", None)
    implementation = python_identity(getattr(args, "implementation_root", None))
    if implementation is not None and getattr(args, "operator_python_root", None) is not None:
        raise ValueError("choose a complete implementation or an ops-only adapter, not both")
    if aot_manifest and implementation is None:
        raise ValueError("AOT baseline requires its complete implementation root")
    identity = artifact_identity(args.library, aot_manifest=aot_manifest)
    case = json.loads(args.case.read_text())
    if not isinstance(case, dict):
        raise ValueError("case JSON must be an object")
    if args.samples < 1 or args.warmup < 1:
        raise ValueError("positive samples and warmup required")
    if len(args.factory.split(":")) != 2:
        raise ValueError("factory must be a module:function reference")
    if args.output.exists():
        raise FileExistsError(f"benchmark directory already exists: {args.output}")
    output = args.output.resolve()
    command = ["msprof", f"--output={output / 'profile'}", "--task-time=on", "--aicpu=on"]
    if args.aic_metrics:
        command.append(f"--aic-metrics={args.aic_metrics}")
    application = [sys.executable, "-m", "deepseek_v4_1_kernels.benchmarks", "_capture",
                   "--request", str(output / "request.json")]
    command.append(f"--application={shlex.join(application)}")
    if args.dry_run:
        print(shlex.join(command))
        return
    output.mkdir(parents=True, exist_ok=False)
    request = dict(factory=args.factory, case=case, artifact=identity, physical=args.physical,
                   seed=args.seed, warmup=args.warmup, samples=args.samples,
                   operator_python=operator_python_identity(getattr(args, "operator_python_root", None)),
                   implementation_python=implementation,
                   harness=harness_identity(),
                   host_cpu_affinity=sorted(os.sched_getaffinity(0)))
    qualification = getattr(args, "qualification", None)
    if qualification is not None:
        checks = json.loads(qualification.read_text())
        if checks.get("validation") != "passed" or any(checks.get(key) != request.get(key)
                for key in ("case", "artifact", "physical", "seed", "factory", "harness", "implementation_python")):
            raise ValueError("qualification must match the artifact, implementation, case, physical device and seed")
        request["qualification"] = str(qualification.resolve())
    _write(output / "request.json", request)
    env = os.environ.copy()
    env.update(ASCEND_RT_VISIBLE_DEVICES=str(args.physical), ASCEND_DEVICE_ID="0",
               TASK_QUEUE_ENABLE="0", DSV41_NATIVE_DIR=str(Path(identity["library"]).parent))
    status = dict(status="failed", command=command)
    try:
        check_command = [sys.executable, "-m", "deepseek_v4_1_kernels.benchmarks", "_check",
                         "--request", str(output / "request.json")]
        if qualification is None:
            with (output / "checks.log").open("x") as log:
                subprocess.run(check_command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        with (output / "capture.log").open("x") as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        # A successful msprof exit alone does not mean the application passed.
        from .msprof import analyze

        report = analyze(output / "profile", output / "plan.json")
        _write(output / "summary.json", report)
        status["status"] = "passed"
        print(json.dumps(report["median_us"]))
    except BaseException as error:
        status["error"] = str(error)
        raise
    finally:
        _write(output / "status.json", status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("run", help="explicitly start one ordinary msprof capture")
    collect.add_argument("--physical", type=int, required=True)
    collect.add_argument("--library", type=Path, required=True)
    collect.add_argument("--factory", required=True, help="module:function returning a Workload")
    collect.add_argument("--case", type=Path, required=True)
    collect.add_argument("--output", type=Path, required=True)
    collect.add_argument("--operator-python-root", type=Path,
                         help="explicit historical ops snapshot matching the baseline ABI")
    collect.add_argument("--implementation-root", type=Path,
                         help="complete historical package, including its own runtime and AF definitions")
    collect.add_argument("--aot-manifest", type=Path, help="exact HEAD AOT schema 3 publication manifest")
    collect.add_argument("--qualification", type=Path,
                         help="reuse a matching independent numerical/Graph checks.json from the same artifact and case")
    collect.add_argument("--seed", type=int, default=6241)
    collect.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    collect.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    collect.add_argument("--aic-metrics", default=None)
    collect.add_argument("--dry-run", action="store_true")
    worker = commands.add_parser("_capture", help=argparse.SUPPRESS)
    worker.add_argument("--request", type=Path, required=True)
    check = commands.add_parser("_check", help=argparse.SUPPRESS)
    check.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    else:
        _capture(args)


if __name__ == "__main__":
    main()
