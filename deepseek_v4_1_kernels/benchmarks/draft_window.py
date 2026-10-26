"""AscendFlow vs Ascend C draft gather Graph event-interval timing."""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

import torch
from ascendflow.runtime.torch import TorchRuntime

from deepseek_v4_1_kernels.ops.attention import DraftWindow
from deepseek_v4_1_kernels.paths import ROOT
from deepseek_v4_1_kernels.tests.support.draft_inputs import data
from deepseek_v4_1_kernels.tests.support.native_draft_window import NativeDraftWindow

GEOMETRIES = ((1, 256), (4, 256), (43, 256), (1, 512))


def artifact(root, batch, capacity):
    return root / f"b{batch}-s{capacity}/draft_window.so"


def benchmark(runtime, root, native, records, graph_calls, samples, selected):
    for batch, capacity in GEOMETRIES:
        if selected and selected != f"{batch}:{capacity}":
            continue
        for backend in ("ascendflow", "ascendc"):
            op = (
                DraftWindow(
                    runtime,
                    batch,
                    capacity=capacity,
                    library=artifact(root, batch, capacity),
                )
                if backend == "ascendflow"
                else NativeDraftWindow(batch, capacity=capacity, library=native)
            )
            inputs = [x.npu() for x in data(batch, capacity)]
            stream = torch.npu.Stream()
            with torch.npu.stream(stream):
                for _ in range(3):
                    op.gather(*inputs)
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                for _ in range(graph_calls):
                    op.gather(*inputs)
            for _ in range(5):
                graph.replay()
            torch.npu.synchronize()
            times = []
            for _ in range(samples):
                start = torch.npu.Event(enable_timing=True)
                stop = torch.npu.Event(enable_timing=True)
                with torch.npu.stream(stream):
                    start.record()
                    graph.replay()
                    stop.record()
                stop.synchronize()
                times.append(start.elapsed_time(stop) * 1000 / graph_calls)
            records.append(
                {
                    "case": f"draft_window/{backend}/B{batch}S{capacity}",
                    "metric": "graph event interval per call; not device task duration",
                    "median_us": statistics.median(times),
                    "samples_us": times,
                    "graph_calls": graph_calls,
                }
            )
            print(
                records[-1]["case"],
                records[-1]["median_us"],
                "us graph interval",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument(
        "--artifacts", type=Path, default=ROOT / "build/tests/draft-window"
    )
    parser.add_argument(
        "--native", type=Path, default=ROOT / "build/native/libdsv41_draft_window.so"
    )
    parser.add_argument("--geometry", default="")
    parser.add_argument("--graph-calls", type=int, default=20)
    parser.add_argument("--samples", type=int, default=25)
    parser.add_argument(
        "--report", type=Path, default=ROOT / "runs/benchmarks/draft_window.json"
    )
    args = parser.parse_args()
    assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(args.physical)
    torch.npu.set_device(0)
    records = []
    with TorchRuntime() as runtime:
        benchmark(
            runtime,
            args.artifacts,
            args.native,
            records,
            args.graph_calls,
            args.samples,
            args.geometry,
        )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps({"physical": args.physical, "cases": records}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
