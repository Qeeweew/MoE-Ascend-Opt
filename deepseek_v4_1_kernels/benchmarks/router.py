"""Interleaved router Graph intervals; use msprof for device task duration."""

import argparse
import json
import os
import statistics
from pathlib import Path

import torch
from deepseek_v4_1_kernels.ops.router import Router
from deepseek_v4_1_kernels.paths import ROOT


def benchmark(ops, tokens, nodes, replays, rounds):
    for e in (384, 128):
        k = 6 if e == 384 else 3
        for m in tokens:
            x = torch.randn(m, e, device="npu")
            bias = torch.randn(e, device="npu") * 0.1
            ids = torch.empty(m, k, dtype=torch.int32, device="npu")
            w = torch.empty(m, k, device="npu")
            graphs = {}
            for name, op in ops.items():
                for _ in range(3):
                    op(x, bias, ids_out=ids, weights_out=w)
                torch.npu.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    for _ in range(nodes):
                        op(x, bias, ids_out=ids, weights_out=w)
                graphs[name] = graph
                for _ in range(3):
                    graph.replay()
                torch.npu.synchronize()
            times = {name: [] for name in ops}
            for trial in range(rounds):
                names = list(ops) if trial % 2 == 0 else list(reversed(ops))
                for name in names:
                    start = torch.npu.Event(enable_timing=True)
                    end = torch.npu.Event(enable_timing=True)
                    start.record()
                    for _ in range(replays):
                        graphs[name].replay()
                    end.record()
                    end.synchronize()
                    times[name].append(start.elapsed_time(end) / (nodes * replays))
            print(
                json.dumps(
                    {
                        "benchmark_E": e,
                        "M": m,
                        "kernels_per_graph": nodes,
                        "replays_per_round": replays,
                        "rounds": rounds,
                        "median_ms": {
                            name: statistics.median(values)
                            for name, values in times.items()
                        },
                        "samples_ms": times,
                        "vector_cores": ops["current"].cores,
                        "metric": "Graph interval per kernel; excludes gate projection",
                    }
                ),
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library-dir", type=Path, default=ROOT / "build/native")
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 6, 8, 128, 2048])
    parser.add_argument("--kernels-per-graph", type=int, default=64)
    parser.add_argument("--replays", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=9)
    args = parser.parse_args()
    if min(*args.tokens, args.kernels_per_graph, args.replays, args.rounds) < 1:
        parser.error("tokens, kernels-per-graph, replays and rounds must be positive")
    assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(args.physical)
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(20261028)
    ops = {}
    if args.baseline_dir is not None:
        ops["baseline"] = Router(library_dir=args.baseline_dir)
    ops["current"] = Router(library_dir=args.library_dir)
    benchmark(ops, args.tokens, args.kernels_per_graph, args.replays, args.rounds)


if __name__ == "__main__":
    main()
