"""Steady NPU Graph timing of already qualified AF artifacts; no builds.

The event interval is divided by the graph's explicit operator count. It is a
graph interval baseline, not a substitute for profiler device task duration.
For device-task evidence wrap this command with msprof --task-time=on.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from ascendflow import TorchRuntime
from deepseek_v4_1_kernels.ops.attention import SparseAttention, WindowAttention
from deepseek_v4_1_kernels.ops.elementwise import ClippedSwiGLU, RMSNorm
from deepseek_v4_1_kernels.paths import ROOT
from deepseek_v4_1_kernels.tests.references.attention import attention_data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical", type=int, default=4)
    p.add_argument("--artifacts", type=Path, default=ROOT / "build/af-agent")
    p.add_argument(
        "--output", type=Path, default=ROOT / "runs/af-agent/graph-performance.json"
    )
    p.add_argument("--graph-calls", type=int, default=20)
    p.add_argument("--samples", type=int, default=25)
    p.add_argument(
        "--only",
        choices=("all", "rms_norm", "clipped_swiglu", "swa", "c1", "c2"),
        default="all",
    )
    args = p.parse_args()
    assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(args.physical)
    health = subprocess.check_output(["npu-smi", "info"], text=True)
    assert health.count("OK") >= 8
    assert f"No running processes found in NPU {args.physical}" in health
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.manual_seed(391)
    records = []
    with TorchRuntime() as runtime:
        for name in ("rms_norm", "clipped_swiglu", "swa", "c1", "c2"):
            if args.only not in {"all", name}:
                continue
            entry = {"swa": "swa_mla", "c1": "sparse_mla", "c2": "sparse_mla"}.get(
                name, name
            )
            library = args.artifacts / name / (entry + ".so")
            cls = {
                "rms_norm": RMSNorm,
                "clipped_swiglu": ClippedSwiGLU,
                "swa": WindowAttention,
                "c1": SparseAttention,
                "c2": SparseAttention,
            }[name]
            op = (
                cls(runtime, ratio=2 if name == "c2" else 1)
                if name in {"c1", "c2"}
                else cls(runtime)
            )
            library = Path(op.kernel.library._name)
            for m in (
                (1, 6, 128, 2048) if name in {"rms_norm", "clipped_swiglu"} else (6,)
            ):
                if name in {"swa", "c1", "c2"}:
                    cpu = attention_data(name, 1, 6, 4096, "full", [6])
                    inputs = [x.npu() for x in cpu]
                else:
                    d = 5120 if name == "rms_norm" else 2304
                    x = torch.randn(m, d, device="npu", dtype=torch.bfloat16)
                    other = torch.randn(
                        (d,) if name == "rms_norm" else (m, d),
                        device="npu",
                        dtype=torch.bfloat16,
                    )
                    inputs = [x, other]
                output = torch.empty_like(inputs[0])
                stream = torch.npu.Stream()
                with torch.npu.stream(stream):
                    for _ in range(3):
                        op(*inputs, out=output)
                stream.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    for _ in range(args.graph_calls):
                        op(*inputs, out=output)
                for _ in range(5):
                    graph.replay()
                torch.npu.synchronize()
                times = []
                for _ in range(args.samples):
                    start = torch.npu.Event(enable_timing=True)
                    stop = torch.npu.Event(enable_timing=True)
                    with torch.npu.stream(stream):
                        start.record()
                        graph.replay()
                        stop.record()
                    stop.synchronize()
                    times.append(start.elapsed_time(stop) * 1000 / args.graph_calls)
                record = {
                    "operator": name,
                    "tokens": m,
                    "us_per_call_median": statistics.median(times),
                    "samples_us": times,
                    "graph_calls": args.graph_calls,
                    "library": str(library),
                    "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
                }
                if name in {"swa", "c1", "c2"}:
                    record.update(
                        {
                            "context": 4096,
                            "heads": 64,
                            "head_dim": 512,
                            "window": 128,
                            "topk": 0 if name == "swa" else 512,
                        }
                    )
                records.append(record)
                print(
                    name,
                    m,
                    record["us_per_call_median"],
                    "us/call graph interval",
                    flush=True,
                )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "physical_device": args.physical,
                "metric": "NPU event graph interval / calls, includes graph execution overhead",
                "qualification": "baseline; no optimized-performance or end-to-end claim",
                "cases": records,
                "health": health,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
