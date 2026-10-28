"""Matched CPU MoE vs streamed NPU prefill, no model server or forward JIT.

Synthetic packed experts with actual H=5120/I=2304 and an active subset.
NPU timing includes routing, packed weight staging/H2D, decode, GEMMs and scatter.
CPU timing includes quantization, routing, activation and NUMA reduction,
excluding NPU activation transfers. Both exclude checkpoint loading and its
one-time CPU packing; NPU timing includes per-call CPU panel repacking.
"""

import argparse
import importlib
import json
import statistics
import time
from itertools import product
from pathlib import Path

import torch
from deepseek_v4_1_kernels.runtime.mxfp4_prefill import StreamedMXFP4MoE


def main():
    importlib.import_module("nanovllm_ext")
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
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--tile-rows", type=int, default=1024)
    parser.add_argument("--transfer-slots", type=int, default=8)
    parser.add_argument(
        "--fused-routing",
        action="store_true",
        help="include the server's logits-to-expert-buckets path instead of explicit IDs/sort",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-cpu", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 1:
        parser.error("repeats and warmup must be positive")
    if args.transfer_slots < 2:
        parser.error("at least two transfer slots are required")
    if args.fused_routing and args.experts != 384:
        parser.error("the fused target-model benchmark requires --experts 384 (top-6)")
    active_counts = args.active_experts or [args.experts]
    if any(count < 1 or count > args.experts for count in active_counts):
        parser.error("active expert counts must be between 1 and --experts")
    torch.set_num_threads(1)
    h, inter, topk = 5120, 2304, min(6, args.experts)
    if args.fused_routing and any(count < topk for count in active_counts):
        parser.error("fused routing requires at least top-k distinct active experts")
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
    runner = StreamedMXFP4MoE(
        engine,
        h,
        inter,
        args.experts,
        tile_rows=args.tile_rows,
        slots=args.transfer_slots,
    )
    if args.fused_routing:
        from deepseek_v4_1_kernels.ops.router import Router

        router = Router()
    results = []
    for rows, active_count in product(args.tokens, active_counts):
        x = torch.randn(rows, h, generator=rng).bfloat16()
        ids = (
            torch.arange(rows * topk, dtype=torch.int32).reshape(rows, topk)
            % active_count
        ).contiguous()
        route = torch.full((rows, topk), 1 / topk)
        dx, di, dw = [t.to("npu") for t in (x, ids, route)]
        if args.fused_routing:
            logits = torch.full((rows, args.experts), -30.0, device="npu")
            logits.scatter_(1, di.long(), 1.0)
            bias = torch.arange(args.experts, device="npu", dtype=torch.float32) * 1e-5
            alternate = torch.zeros_like(bias)
            mask = torch.zeros(rows, device="npu", dtype=torch.int32)

        def execute():
            if not args.fused_routing:
                return runner(dx, di, dw)
            plan = router.route(
                logits, bias, factor=1.0, alternate_bias=alternate, image_mask=mask
            )
            return runner.finish(
                runner.start(dx, plan.ids, plan.weights, routing_plan=plan)
            )

        for _ in range(args.warmup):
            _output = execute()
            torch.npu.synchronize()
        samples = []
        for _ in range(args.repeats):
            before = time.perf_counter()
            _output = execute()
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
        active = min(active_count, rows * topk)
        weight_bytes = active * runner.workspace.ops.bytes
        stats = {
            "active_experts": active,
            "routes": rows * topk,
            "weight_bytes": weight_bytes,
            "tokens": rows,
            "expert_pool": args.experts,
            "topk": topk,
            "route_distribution": "round_robin",
            "npu_tflops": 6 * rows * topk * h * inter / npu_ms / 1e9,
            "npu_ms": npu_ms,
            "cpu_ms": statistics.median(cpu_samples) if cpu_samples else None,
            "effective_weight_GBps": weight_bytes / npu_ms / 1e6,
            "device_workspace_MiB": runner.workspace.workspace_bytes / 2**20,
            "pinned_MiB": runner.workspace.ops.bytes * runner.workspace.slots / 2**20,
            "pinned_numa_node": runner.workspace.numa_node,
            "coordinator_cpus": sorted(runner.workspace.cpu_affinity),
            "npu_samples_ms": samples,
            "warmup": args.warmup,
            "cpu_tp": 4,
            "workers_per_numa": 20,
            "tile_rows": args.tile_rows,
            "transfer_slots": args.transfer_slots,
            "routing": "fused_logits" if args.fused_routing else "explicit_ids",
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
