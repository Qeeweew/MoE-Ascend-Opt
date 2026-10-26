"""ced Graph event-interval benchmark; separate from correctness qualification."""

import argparse
import json
from pathlib import Path

import torch

from deepseek_v4_1_kernels.ops.ced import CED, tail_capacity
from deepseek_v4_1_kernels.paths import ROOT


def benchmark(op):
    for length in (6, 129, 8192):
        cu_cpu = [0, length]
        cu = torch.tensor(cu_cpu, dtype=torch.int32, device="npu")
        capacity = tail_capacity(cu_cpu)
        md = op.metadata(cu, capacity=capacity)
        x = torch.randn(length, 4, 5120).bfloat16().npu()
        y = torch.empty(capacity, 4, 5120, dtype=torch.bfloat16, device="npu")
        dest = torch.zeros_like(x)
        operations = {
            "metadata": lambda: op.metadata(cu, capacity=capacity, out=md),
            "gather_mHC": lambda: op.gather(x, md.row_map, out=y),
            "scatter_mHC": lambda: op.scatter(y, md.row_map, dest),
        }
        for name, fn in operations.items():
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
                for _ in range(30):
                    g.replay()
                b.record()
                b.synchronize()
                times.append(a.elapsed_time(b) / 30)
            print(
                json.dumps(
                    {
                        "benchmark": name,
                        "full_rows": length,
                        "tail_rows": capacity,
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
    op = CED(library_dir=args.library_dir)
    benchmark(op)


if __name__ == "__main__":
    main()
