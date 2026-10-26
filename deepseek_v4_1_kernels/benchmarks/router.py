"""router Graph event-interval benchmark; separate from correctness qualification."""

import argparse
import json
from pathlib import Path

import torch

from deepseek_v4_1_kernels.ops.router import Router
from deepseek_v4_1_kernels.paths import ROOT


def benchmark(op):
    for e in (384, 128):
        k = 6 if e == 384 else 3
        for m in (1, 6, 128, 2048):
            x = torch.randn(m, e, device="npu")
            bias = torch.zeros(e, device="npu")
            ids = torch.empty(m, k, dtype=torch.int32, device="npu")
            w = torch.empty(m, k, device="npu")
            for _ in range(2):
                op(x, bias, ids_out=ids, weights_out=w)
            torch.npu.synchronize()
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g):
                op(x, bias, ids_out=ids, weights_out=w)
            times = []
            for _ in range(5):
                start = torch.npu.Event(enable_timing=True)
                end = torch.npu.Event(enable_timing=True)
                start.record()
                for _ in range(30):
                    g.replay()
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end) / 30)
            print(
                json.dumps(
                    {
                        "benchmark_E": e,
                        "M": m,
                        "median_ms": sorted(times)[2],
                        "vector_cores": op.cores,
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
    op = Router(library_dir=args.library_dir)
    benchmark(op)


if __name__ == "__main__":
    main()
