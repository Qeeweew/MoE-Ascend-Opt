"""Fixed-input hot-weight NPU Graph baselines; no compilation or model claim."""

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
from deepseek_v4_1_kernels.ops.compressor import CompressorState, ProjectedCompressor
from deepseek_v4_1_kernels.ops.elementwise import ClippedSwiGLU
from deepseek_v4_1_kernels.ops.projection import (
    DenseProjection,
    SharedMLP,
    WoAProjection,
)
from deepseek_v4_1_kernels.paths import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, default=4)
    parser.add_argument(
        "--only",
        choices=("all", "dense-c2", "wo-a", "shared", "c1", "c2"),
        default="all",
    )
    parser.add_argument("--tokens", type=int, nargs="+", default=[6, 256])
    parser.add_argument("--samples", type=int, default=25)
    parser.add_argument("--graph-calls", type=int, default=20)
    parser.add_argument(
        "--artifacts", type=Path, default=ROOT / "build/projection-agent"
    )
    parser.add_argument(
        "--compressor-library",
        type=Path,
        default=ROOT / "build/compressor-agent/libdsv41_kernels.so",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "runs/projection-agent/performance.json"
    )
    args = parser.parse_args()
    assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(args.physical)
    assert min(args.tokens) > 0
    health = subprocess.check_output(["npu-smi", "info"], text=True)
    assert (
        health.count("OK") >= 8
        and f"No running processes found in NPU {args.physical}" in health
    )
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.manual_seed(29183)
    records = []
    base = args.artifacts
    with TorchRuntime() as runtime:
        for name in ("dense-c2", "wo-a", "shared", "c1", "c2"):
            if args.only not in ("all", name):
                continue
            for m in args.tokens:
                libraries = []
                if name == "dense-c2":
                    path = base / "dense-c2/dense_projection.so"
                    libraries.append(path)
                    op = DenseProjection(runtime, k=5120, columns=512, out_dtype="f32")
                    x = torch.randn((m, 5120), device="npu", dtype=torch.bfloat16)
                    weight = torch.randn(
                        (1, 5120, 512), device="npu", dtype=torch.bfloat16
                    )
                    out = torch.empty((m, 512), device="npu", dtype=torch.float32)

                    def call(op=op, x=x, weight=weight, out=out):
                        op(x, weight, out=out)
                elif name == "wo-a":
                    path = base / "wo-a-real/wo_a_projection.so"
                    libraries.append(path)
                    op = WoAProjection(runtime)
                    x = torch.randn((m, 8, 4096), device="npu", dtype=torch.bfloat16)
                    weight = torch.randn(
                        (8, 1024, 4096), device="npu", dtype=torch.bfloat16
                    )
                    out = torch.empty((m, 8, 1024), device="npu", dtype=torch.bfloat16)

                    def call(op=op, x=x, weight=weight, out=out):
                        op(x, weight, out=out)
                elif name == "shared":
                    paths = [
                        base / "dense-up/dense_projection.so",
                        base / "dense-down/dense_projection.so",
                        base / "swiglu/clipped_swiglu.so",
                    ]
                    libraries.extend(paths)
                    op = SharedMLP(
                        DenseProjection(runtime, k=5120, columns=2304),
                        DenseProjection(runtime, k=5120, columns=2304),
                        DenseProjection(runtime, k=2304, columns=5120),
                        ClippedSwiGLU(runtime),
                        torch.randn(
                            (1, 5120, 2304), device="npu", dtype=torch.bfloat16
                        ),
                        torch.randn(
                            (1, 5120, 2304), device="npu", dtype=torch.bfloat16
                        ),
                        torch.randn(
                            (1, 2304, 5120), device="npu", dtype=torch.bfloat16
                        ),
                    )
                    x = torch.randn((m, 5120), device="npu", dtype=torch.bfloat16)
                    scratch = {
                        k: torch.empty((m, n), device="npu", dtype=torch.bfloat16)
                        for k, n in (
                            ("gate", 2304),
                            ("up", 2304),
                            ("activation", 2304),
                            ("out", 5120),
                        )
                    }

                    def call(op=op, x=x, scratch=scratch):
                        op(x, **scratch)
                else:
                    libraries.append(args.compressor_library)
                    ratio = 1 if name == "c1" else 2
                    state = CompressorState.allocate(1)
                    op = ProjectedCompressor(
                        ratio,
                        torch.ones(512, device="npu"),
                        state,
                        library=args.compressor_library,
                    )
                    x = torch.randn(
                        (m, 512),
                        device="npu",
                        dtype=torch.bfloat16 if ratio == 1 else torch.float32,
                    )
                    scores = torch.randn((m, 512), device="npu") if ratio == 2 else None
                    cu = torch.tensor([0, m], dtype=torch.int32, device="npu")
                    ids = torch.zeros(1, dtype=torch.int32, device="npu")
                    accepted = torch.tensor([m], dtype=torch.int32, device="npu")
                    latent = torch.empty((m, 512), dtype=torch.bfloat16, device="npu")
                    pool = torch.empty((m, 512), device="npu")
                    pos = torch.empty(m, dtype=torch.int64, device="npu")
                    rope = torch.empty_like(pos)
                    accepted_pos = torch.empty_like(pos)
                    accepted_rope = torch.empty_like(pos)
                    starts = torch.empty(1, dtype=torch.int64, device="npu")
                    status = torch.empty(1, dtype=torch.int32, device="npu")

                    def call(
                        op=op,
                        x=x,
                        scores=scores,
                        cu=cu,
                        ids=ids,
                        accepted=accepted,
                        latent=latent,
                        pool=pool,
                        pos=pos,
                        rope=rope,
                        starts=starts,
                        status=status,
                        accepted_pos=accepted_pos,
                        accepted_rope=accepted_rope,
                    ):
                        p = op.prepare(
                            x,
                            scores,
                            cu,
                            ids,
                            out=latent,
                            pooled=pool,
                            positions=pos,
                            rope_positions=rope,
                            starts=starts,
                        )
                        op.commit(
                            p,
                            accepted,
                            positions=accepted_pos,
                            rope_positions=accepted_rope,
                            status=status,
                        )

                stream = torch.npu.Stream()
                with torch.npu.stream(stream):
                    for _ in range(3):
                        call()
                stream.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    for _ in range(args.graph_calls):
                        call()
                for _ in range(5):
                    graph.replay()
                torch.npu.synchronize()
                values = []
                for _ in range(args.samples):
                    start, stop = (
                        torch.npu.Event(enable_timing=True),
                        torch.npu.Event(enable_timing=True),
                    )
                    with torch.npu.stream(stream):
                        start.record()
                        graph.replay()
                        stop.record()
                    stop.synchronize()
                    values.append(start.elapsed_time(stop) * 1000 / args.graph_calls)
                record = {
                    "operator": name,
                    "tokens": m,
                    "graph_interval_us_median": statistics.median(values),
                    "samples_us": values,
                    "calls_per_graph": args.graph_calls,
                    "libraries": [
                        {
                            "path": str(path.resolve()),
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        }
                        for path in libraries
                    ],
                }
                records.append(record)
                print(
                    name,
                    m,
                    record["graph_interval_us_median"],
                    "us/graph call",
                    flush=True,
                )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "physical": args.physical,
                "cases": records,
                "health": health,
                "qualification": "fixed-input/hot-weight Graph baseline, not device task duration or model throughput",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
