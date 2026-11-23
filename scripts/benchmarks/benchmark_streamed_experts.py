"""Compare routed MoE formats in the same NPU process using streaming or the CPU callback."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
import torch_npu

from cpu_moe.benchmarks.benchmark_quarot_moe import load
from moe_ascend_npu.offload.prefill import StreamedMoE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--backend", choices=("streaming", "callback"), default="streaming")
    parser.add_argument("--experts", type=int, default=12)
    parser.add_argument("--rows", type=int, nargs="+", default=[128, 1024, 8192])
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--routing", choices=("uniform", "skewed"), default="uniform")
    parser.add_argument("--tile-rows", type=int, default=1024)
    parser.add_argument("--slots", type=int, default=8)
    args = parser.parse_args()
    if args.experts < 6 or min(args.rows) < 1 or min(args.rounds, args.warmup) < 1:
        parser.error("at least six experts and positive token and round counts required")
    physical = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    if not physical.isdigit():
        parser.error("select one physical card with ASCEND_RT_VISIBLE_DEVICES")
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    torch.ops.load_library(str(args.library.resolve()))
    nodes, workers = [0, 1, 2, 3], 20
    os.environ["NANOVLLM_TP_THREADS_PER_NODE"] = str(workers)
    runners = []
    for model in args.models:
        name, handle, h = load(model, args.experts, nodes, workers)
        cfg = json.loads((model / "config.json").read_text())["text_config"]
        if args.backend == "streaming":
            runner = StreamedMoE(handle, h, cfg["moe_intermediate_size"], args.experts,
                                 slots=args.slots, tile_rows=args.tile_rows, topk=6,
                                 limit=cfg["swiglu_limit"])
        else:
            from moe_ascend_npu.offload.bridge import CPUBridge
            runner = CPUBridge(handle)
        runners.append((name, h, runner, handle.weight_format(), handle.packed_bytes() // args.experts))
    (h,) = {width for _, width, *_ in runners}
    rng = torch.Generator().manual_seed(461)
    for m in args.rows:
        x = torch.randn((m, h), generator=rng).bfloat16().npu()
        if args.routing == "uniform":
            ids = (torch.arange(m * 6, dtype=torch.int32) % args.experts).reshape(m, 6)
        else:
            # Six distinct experts per token, with higher probability for hot experts.
            prob = torch.arange(1, args.experts + 1, dtype=torch.float32).reciprocal()
            ids = torch.multinomial(prob.expand(m, -1), 6, generator=rng).int()
        counts = ids.flatten().bincount(minlength=args.experts)
        live = counts[counts > 0]
        ids = ids.npu()
        weights = torch.rand((m, 6), generator=rng).softmax(-1).npu()
        torch.npu.synchronize()
        times = [[] for _ in runners]
        for rnd in range(args.warmup + args.rounds):
            for j in range(len(runners)):
                k = (j + rnd) % len(runners)
                start = perf_counter_ns()
                runner = runners[k][2]
                runner.finish(runner.start(x, ids, weights))
                torch.npu.synchronize()
                if rnd >= args.warmup:
                    times[k].append((perf_counter_ns() - start) / 1e6)
        baseline = next((samples for (_, _, _, fmt, _), samples in zip(runners, times)
                         if fmt == "mxfp4"), None)
        for (name, _, runner, _, packed_bytes), samples in zip(runners, times):
            streamed = args.backend == "streaming"
            paired_gain = None if baseline is None else median(
                100 * (base - sample) / base for base, sample in zip(baseline, samples)
            )
            print(json.dumps(dict(model=name, physical_npu=int(physical), rows=m, topk=6,
                                  active=live.numel(), routing=args.routing, warmup=args.warmup,
                                  min_expert_rows=live.min().item(), max_expert_rows=live.max().item(),
                                  nodes=nodes, workers=workers,
                                  backend=args.backend,
                                  tile_rows=args.tile_rows if streamed else None,
                                  slots=args.slots if streamed else None,
                                  packed_bytes_per_expert=packed_bytes,
                                  h2d_weight_bytes=live.numel() * packed_bytes if streamed else 0,
                                  workspace_bytes=runner.workspace.workspace_bytes if streamed else None,
                                  paired_latency_reduction_pct_vs_mxfp4=paired_gain,
                                  median_ms=median(samples), rounds_ms=samples)), flush=True)


if __name__ == "__main__":
    main()
