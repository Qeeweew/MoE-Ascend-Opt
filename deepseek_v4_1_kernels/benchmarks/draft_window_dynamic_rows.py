"""Matched old/new AF gather: usual six-token window and two127-row edges."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from ascendflow import TorchRuntime
from deepseek_v4_1_kernels.ops.attention import DraftWindow
from deepseek_v4_1_kernels.paths import ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical", type=int, default=6)
    p.add_argument(
        "--old",
        type=Path,
        default=ROOT / "build/af-draft-window-final/b1-s256/draft_window.so",
    )
    p.add_argument(
        "--new",
        type=Path,
        default=ROOT / "build/af-draft-window-dynamic/b1-s256/draft_window.so",
    )
    p.add_argument(
        "--report", type=Path, default=ROOT / "runs/dynamic-rows-profile/intervals.json"
    )
    a = p.parse_args()
    assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(a.physical)
    health = subprocess.check_output(["npu-smi", "info"], text=True)
    assert (
        health.count("OK") >= 8
        and f"No running processes found in NPU {a.physical}" in health
    )
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(4)
    torch.manual_seed(8271)
    records = []
    with TorchRuntime() as runtime:
        for count, prefix in ((6, 127), (126, 129)):
            inputs = [
                torch.randn(8, 128, 1, 512).bfloat16().npu(),
                torch.randperm(8).int().reshape(1, 8).npu(),
                torch.tensor([0, count], dtype=torch.int32, device="npu"),
                torch.tensor([prefix + count], dtype=torch.int32, device="npu"),
            ]
            reference = None
            for name, library in (("binary", a.old), ("dynamic", a.new)):
                op = DraftWindow(runtime, 1)
                op.kernel = runtime.kernel(library, "draft_window")
                stream = torch.npu.Stream()
                stream.wait_stream(torch.npu.current_stream())
                with torch.npu.stream(stream):
                    for _ in range(3):
                        op.gather(*inputs)
                stream.synchronize()
                result = op.window.cpu(), op.visible.cpu()
                if reference is None:
                    reference = result
                else:
                    assert all(torch.equal(x, y) for x, y in zip(result, reference))
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    for _ in range(32):
                        op.gather(*inputs)
                with torch.npu.stream(stream):
                    for _ in range(4):
                        graph.replay()
                stream.synchronize()
                samples = []
                for _ in range(16):
                    begin, end = (
                        torch.npu.Event(enable_timing=True),
                        torch.npu.Event(enable_timing=True),
                    )
                    with torch.npu.stream(stream):
                        begin.record()
                        graph.replay()
                        end.record()
                    end.synchronize()
                    samples.append(begin.elapsed_time(end) * 1000 / 32)
                records.append(
                    {
                        "backend": name,
                        "draft_rows": count,
                        "prefix_rows": prefix,
                        "graph_interval_median_us": statistics.median(samples),
                        "samples_us": samples,
                        "graph_tasks": 640,
                        "excluded_warmup_tasks": 128,
                        "library": str(library.resolve()),
                        "library_sha256": hashlib.sha256(
                            library.read_bytes()
                        ).hexdigest(),
                    }
                )
                print(json.dumps(records[-1]), flush=True)
                del graph
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(
        json.dumps(
            {
                "status": "measured",
                "physical": a.physical,
                "metric": "Graph event interval per call; device tasks require separate profiler CSV",
                "cases": records,
                "health": health,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
