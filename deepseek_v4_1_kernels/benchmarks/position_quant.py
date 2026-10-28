"""position_quant Graph event-interval benchmark; separate from correctness qualification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from deepseek_v4_1_kernels.ops.position_quant import PositionQuant, RopeTables
from deepseek_v4_1_kernels.paths import ROOT


def benchmark(op):
    for m in (1, 6, 128):
        phase = torch.randn(m, 32)
        c = phase.cos().npu()
        s = phase.sin().npu()
        x = torch.randn(m, 64, 512).bfloat16().npu()
        y = torch.empty_like(x)
        q = torch.randn(m, 32, 128).bfloat16().npu()
        qi = torch.empty_like(q, dtype=torch.int8)
        qs = torch.empty((m, 32), dtype=torch.float16, device="npu")
        k = torch.randn(m, 128).bfloat16().npu()
        ki = torch.empty_like(k, dtype=torch.int8)
        ks = torch.empty((m,), dtype=torch.float32, device="npu")
        slots = torch.arange(m, dtype=torch.int64, device="npu")
        kc = torch.empty(
            (max(1, (m + 15) // 16), 16, 128), dtype=torch.int8, device="npu"
        )
        sc = torch.empty(kc.shape[:-1], dtype=torch.float16, device="npu")
        mc = torch.empty((*kc.shape[:-1], 512), dtype=torch.bfloat16, device="npu")
        main_values = x[:, 0, :].contiguous()
        operations = {
            "rope_H64D512": lambda: op.rope(x, c, s, out=y),
            "Qquant": lambda: op.quantize_query(q, out=qi, scale_out=qs),
            "rope_Qquant": lambda: op.quantize_query(
                q, cos=c, sin=s, out=qi, scale_out=qs
            ),
            "Kquant": lambda: op.quantize_key(k, out=ki, scale_out=ks),
            "scatter_index": lambda: op.scatter_index(ki, ks, slots, kc, sc),
            "scatter_bf16": lambda: op.scatter_bf16(main_values, slots, mc),
        }
        for name, fn in operations.items():
            for _ in range(2):
                fn()
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                fn()
            durations = []
            for _ in range(5):
                start = torch.npu.Event(enable_timing=True)
                end = torch.npu.Event(enable_timing=True)
                start.record()
                for _ in range(50):
                    graph.replay()
                end.record()
                end.synchronize()
                durations.append(start.elapsed_time(end) / 50)
            print(
                json.dumps(
                    {
                        "benchmark": name,
                        "M": m,
                        "median_ms": sorted(durations)[2],
                        "vector_cores": op.cores,
                    }
                ),
                flush=True,
            )


def cache_gather_benchmark(op):
    cc = torch.randn(257, 32, device="npu")
    sc = torch.randn(257, 32, device="npu")
    for m in (1, 6, 128):
        positions = torch.arange(m, dtype=torch.int64, device="npu")
        slots = positions.clone()
        out = RopeTables(
            torch.empty(m, 32, device="npu"),
            torch.empty(m, 32, device="npu"),
            torch.empty(m, dtype=torch.int32, device="npu"),
            torch.empty(m, dtype=torch.int64, device="npu"),
        )

        def fn():
            return op.gather_cos_sin(cc, sc, positions, slots=slots, out=out)

        for _ in range(2):
            fn()
        torch.npu.synchronize()
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            fn()
        times = []
        for _ in range(5):
            a = torch.npu.Event(enable_timing=True)
            b = torch.npu.Event(enable_timing=True)
            a.record()
            for _ in range(50):
                g.replay()
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b) / 50)
        print(
            json.dumps(
                {
                    "benchmark": "compact_cos_sin_gather_with_slots",
                    "M": m,
                    "median_ms": sorted(times)[2],
                }
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library-dir", type=Path, default=ROOT / "build/native")
    parser.add_argument("--physical", type=int, required=True)
    args = parser.parse_args()
    import os

    assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(args.physical)
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    op = PositionQuant(library_dir=args.library_dir)
    benchmark(op)
    cache_gather_benchmark(op)


if __name__ == "__main__":
    main()
