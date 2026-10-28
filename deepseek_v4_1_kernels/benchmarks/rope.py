"""Interleaved old/new RoPE timing; excludes allocation and trig generation."""

import argparse
import json
import os
import statistics
from pathlib import Path

import torch
from deepseek_v4_1_kernels.ops.position_quant import PositionQuant
from deepseek_v4_1_kernels.paths import ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical", type=int, required=True)
    p.add_argument("--library-dir", type=Path, default=ROOT / "build/native")
    p.add_argument("--baseline-dir", type=Path)
    p.add_argument("--tokens", type=int, nargs="+", default=[1, 6, 8, 8192, 32768])
    p.add_argument("--out-of-place", action="store_true")
    p.add_argument("--inverse", action="store_true")
    p.add_argument("--rounds", type=int, default=9)
    a = p.parse_args()
    if min(*a.tokens, a.rounds) < 1:
        p.error("tokens and rounds must be positive")
    assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(a.physical)
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(20261028)
    ops = {}
    if a.baseline_dir is not None:
        ops["baseline"] = PositionQuant(library_dir=a.baseline_dir)
    ops["current"] = PositionQuant(library_dir=a.library_dir)
    for m in a.tokens:
        for h, d in ((64, 512), (32, 128), (1, 512), (1, 128)):
            x = torch.randn(m, h, d, dtype=torch.bfloat16, device="npu")
            y = torch.empty_like(x) if a.out_of_place else x
            # Both paths always execute the same arithmetic. Identity trig
            # keeps repeated in-place replay inputs finite and unchanged.
            c = torch.ones(m, 32, device="npu")
            s = torch.zeros_like(c)
            nodes = 16 if m < 128 else 1
            graphs = {}
            for name, op in ops.items():
                for _ in range(3):
                    op.rope(x, c, s, inverse=a.inverse, out=y)
                torch.npu.synchronize()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    for _ in range(nodes):
                        op.rope(x, c, s, inverse=a.inverse, out=y)
                graphs[name] = g
                for _ in range(3):
                    g.replay()
                torch.npu.synchronize()
            times = {name: [] for name in ops}
            for trial in range(a.rounds):
                names = list(ops) if trial % 2 == 0 else list(reversed(ops))
                for name in names:
                    begin = torch.npu.Event(enable_timing=True)
                    end = torch.npu.Event(enable_timing=True)
                    begin.record()
                    for _ in range(3):
                        graphs[name].replay()
                    end.record()
                    end.synchronize()
                    times[name].append(begin.elapsed_time(end) / (3 * nodes))
            print(
                json.dumps(
                    {
                        "M": m,
                        "H": h,
                        "D": d,
                        "inplace": not a.out_of_place,
                        "inverse": a.inverse,
                        "kernels_per_graph": nodes,
                        "rounds": a.rounds,
                        "median_ms": {
                            name: statistics.median(v) for name, v in times.items()
                        },
                        "samples_ms": times,
                        "metric": "Graph interval per RoPE; no allocation, trig gather or conversion",
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
