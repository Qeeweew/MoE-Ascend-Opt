"""Compare the CPU routed kernels on matching experts from two V4.1 exports."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
from safetensors import safe_open


def load(model, experts, nodes, workers):
    config = json.loads((model / "config.json").read_text())["text_config"]
    h, i = config["hidden_size"], config["moe_intermediate_size"]
    args = (experts, h, i, len(nodes), nodes, workers, config["swiglu_limit"])
    fmt = config.get("dsv41_target_moe_format")
    if fmt == "quarot_h32_int4_g32_v1":
        mid_h = int(config.get("quarot_g32_mid_hadamard", 32))
        inter = bool(config.get("quarot_g32_interleaved", (i % 256) == 0))
        engine = torch.classes.nanovllm.QuaRotG32MoE(*args, inter, True, mid_h)
    elif fmt is None:
        engine = torch.classes.nanovllm.MXFP4MoE(*args, True)
    else:
        raise ValueError(f"unknown target expert format {fmt}")
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    for expert in range(experts):
        tensors = []
        for proj in ("w1", "w3", "w2"):
            for kind in ("weight", "scale"):
                name = f"layers.0.ffn.experts.{expert}.{proj}.{kind}"
                with safe_open(model / index[name], framework="pt") as f:
                    tensors.append(f.get_tensor(name).view(torch.uint8))
        engine.load_expert(expert, *tensors)
    return model.name, engine, h


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--experts", type=int, default=24)
    p.add_argument("--nodes", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--calls", type=int, default=12)
    args = p.parse_args()
    if args.experts < 6 or min(args.calls, args.rounds, args.workers) < 1:
        p.error("at least six experts and positive calls, rounds and workers required")
    os.environ["NANOVLLM_TP_THREADS_PER_NODE"] = str(args.workers)
    torch.set_num_threads(1)
    torch.ops.load_library(str(args.library.resolve()))
    engines = [load(m, args.experts, args.nodes, args.workers) for m in args.models]
    (hidden,) = {h for _, _, h in engines}
    gen = torch.Generator().manual_seed(421)
    for rows, step in ((1, 6), (4, 6), (4, 3), (4, 0), (32, 6)):
        x = torch.randn(rows, hidden, generator=gen).bfloat16()
        weight = torch.rand(rows, 6, generator=gen).softmax(-1)
        first = torch.arange(rows, dtype=torch.int32)[:, None] * step
        base = (first + torch.arange(6, dtype=torch.int32)) % args.experts
        routes = [(base + e) % args.experts for e in range(0, args.experts, 6)]
        times = [[] for _ in engines]
        for rnd in range(args.rounds + 1):
            for j in range(len(engines)):
                index = (j + rnd) % len(engines)
                engine = engines[index][1]
                start = perf_counter_ns()
                for call in range(args.calls):
                    engine.forward(x, routes[(rnd * args.calls + call) % len(routes)], weight)
                elapsed = (perf_counter_ns() - start) / (args.calls * 1e6)
                if rnd:
                    times[index].append(elapsed)
        for (name, engine, _), samples in zip(engines, times):
            result = {
                "model": name,
                "rows": rows,
                "topk": 6,
                "active": base.unique().numel(),
                "row_step": step,
                "experts": args.experts,
                "bytes_per_expert": engine.packed_bytes() // args.experts,
                "nodes": args.nodes,
                "workers_per_node": args.workers,
                "calls": args.calls,
                "median_ms": median(samples),
                "rounds_ms": samples,
            }
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
