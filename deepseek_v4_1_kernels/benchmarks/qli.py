"""QLI Graph event-interval benchmark; setup is excluded from replay timing."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.paths import ROOT
from deepseek_v4_1_kernels.tests.support.qli_fixtures import make_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument("--library-dir", type=Path, default=ROOT / "build/native")
    args = parser.parse_args()
    assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(args.physical)
    torch.npu.set_device(0)
    root = args.library_dir
    for m in (1, 6, 128):
        plan, inputs, _ = make_case([m], [16384], mode="off", library_dir=root)
        for _ in range(4):
            plan.run(*inputs)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            plan.run(*inputs)
        durations = []
        for _ in range(5):
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            for _ in range(30):
                graph.replay()
            end.record()
            torch.npu.synchronize()
            durations.append(start.elapsed_time(end) / 30)
        print(
            json.dumps(
                {
                    "benchmark_rows": m,
                    "length": 16384,
                    "median_ms": sorted(durations)[2],
                    "cores": plan.cores,
                    "includes": "QK + relu + head reduction + topk; graph replay; excludes metadata and quantization",
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
