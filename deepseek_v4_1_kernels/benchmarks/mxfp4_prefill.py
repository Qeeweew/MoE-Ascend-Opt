"""Matched CPU MoE vs streamed NPU prefill, no model server or forward JIT.

Synthetic packed experts with actual H=5120/I=2304 and an active subset.
NPU timing includes routing, packed weight staging/H2D, decode, GEMMs and scatter.
CPU timing includes quantization, routing, activation and NUMA reduction,
excluding NPU activation transfers. Both exclude checkpoint loading and its
one-time CPU packing; NPU timing includes per-call CPU panel repacking.
"""

import argparse
import json
import statistics
import time
from itertools import product
from pathlib import Path

import torch
import torch_npu
import nanovllm_ext  # noqa: F401

from deepseek_v4_1_kernels.runtime.mxfp4_prefill import StreamedMXFP4MoE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokens", type=int, nargs="+", default=[4096, 8192, 16384, 32768]
    )
    parser.add_argument("--experts", type=int, default=384)
    parser.add_argument(
        "--active-experts",
        type=int,
        nargs="+",
        help="Route to each subset size while keeping the full expert pool resident",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--tile-rows", type=int, default=1024)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-cpu", action="store_true")
    args = parser.parse_args()
    active_counts = args.active_experts or [args.experts]
    if any(count < 1 or count > args.experts for count in active_counts):
        parser.error("active expert counts must be between 1 and --experts")
    torch.set_num_threads(1)
    h, inter, topk = 5120, 2304, min(6, args.experts)
    engine = torch.classes.nanovllm.MXFP4MoE(
        args.experts, h, inter, 4, [0, 1, 2, 3], 20, 10.0, True
    )
    rng = torch.Generator().manual_seed(281)
    weight = []
    for n, k in ((inter, h), (inter, h), (h, inter)):
        weight += [
            torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=rng),
            torch.full((n, k // 32), 120, dtype=torch.uint8),
        ]
    for expert in range(args.experts):
        weight[0][0, 0] = expert % 256
        engine.load_expert(expert, *weight)
    del weight
    runner = StreamedMXFP4MoE(engine, h, inter, args.experts, tile_rows=args.tile_rows)
    results = []
    for rows, active_count in product(args.tokens, active_counts):
        x = torch.randn(rows, h, generator=rng).bfloat16()
        ids = (
            torch.arange(rows * topk, dtype=torch.int32).reshape(rows, topk)
            % active_count
        ).contiguous()
        route = torch.full((rows, topk), 1 / topk)
        dx, di, dw = [t.to("npu") for t in (x, ids, route)]
        output = runner(dx, di, dw)
        torch.npu.synchronize()
        samples = []
        for _ in range(args.repeats):
            before = time.perf_counter()
            output = runner(dx, di, dw)
            torch.npu.synchronize()
            samples.append((time.perf_counter() - before) * 1000)
        npu_ms = statistics.median(samples)
        cpu_samples = []
        if not args.skip_cpu:
            engine.forward(x, ids, route)
            for _ in range(args.repeats):
                before = time.perf_counter()
                engine.forward(x, ids, route)
                cpu_samples.append((time.perf_counter() - before) * 1000)
        stats = {
            **runner.last_routes,
            "tokens": rows,
            "expert_pool": args.experts,
            "topk": topk,
            "route_distribution": "round_robin",
            "npu_tflops": 6 * rows * topk * h * inter / npu_ms / 1e9,
            "npu_ms": npu_ms,
            "cpu_ms": statistics.median(cpu_samples) if cpu_samples else None,
            "effective_weight_GBps": runner.last_routes["weight_bytes"] / npu_ms / 1e6,
            "device_workspace_MiB": runner.workspace.workspace_bytes / 2**20,
            "pinned_MiB": runner.workspace.ops.bytes * runner.workspace.slots / 2**20,
            "pinned_numa_node": runner.workspace.numa_node,
            "coordinator_cpus": sorted(runner.workspace.cpu_affinity),
            "npu_samples_ms": samples,
            "cpu_tp": 4,
            "workers_per_numa": 20,
            "tile_rows": args.tile_rows,
        }
        if cpu_samples:
            stats["speedup"] = stats["cpu_ms"] / npu_ms
        print(json.dumps(stats), flush=True)
        results.append(stats)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
