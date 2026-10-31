"""Native attention widths and actual TP-aligned decode Graph padding on 910B."""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from ascendflow import TorchRuntime
from deepseek_v4_1_kernels.ops.attention import SparseAttention, WindowAttention
from deepseek_v4_1_kernels.tests.references.attention import attention_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert os.environ["ASCEND_RT_VISIBLE_DEVICES"] == str(args.physical)
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(483)
    records = []
    with TorchRuntime() as runtime:
        for tp in (1, 2, 4):
            heads, dp = 64 // tp, 8 // tp
            for case, batch, rows in (
                ("native-single", 1, 1),
                ("graph-single", tp, tp),
                ("concurrency64", 64 // dp, 64 // dp),
                ("prefill2048", 1, 2048),
            ):
                for mode in ("swa", "c1", "c2"):
                    op = (
                        WindowAttention(runtime, heads=heads)
                        if mode == "swa"
                        else SparseAttention(
                            runtime,
                            heads=heads,
                            ratio=int(mode[1]),
                            window_reuse=batch == 1,
                        )
                    )
                    qlens = [rows] if batch == 1 else [1] * batch
                    cpu = attention_data(
                        mode,
                        batch,
                        rows,
                        16384,
                        "full",
                        qlens,
                        heads=heads,
                        physical_blocks=(4, 4),
                    )
                    if case == "graph-single" and tp > 1:
                        cu = cpu[3] if mode == "swa" else cpu[6]
                        lengths = cpu[4] if mode == "swa" else cpu[7]
                        cu[1:] = 1
                        lengths[1:] = 0
                        if mode != "swa":
                            cpu[8][1:] = 0
                            cpu[9][1:] = 0
                    device = [x.npu() for x in cpu]
                    output = torch.empty_like(device[0])
                    launch = op.bind(*device, out=output)
                    stream = torch.npu.Stream()
                    stream.wait_stream(torch.npu.current_stream())
                    with torch.npu.stream(stream):
                        for _ in range(3):
                            launch()
                    stream.synchronize()
                    calls = 4 if rows == 2048 else 32
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph, stream=stream):
                        for _ in range(calls):
                            launch()
                    for _ in range(3):
                        graph.replay()
                    torch.npu.synchronize()
                    samples = []
                    for _ in range(11):
                        start, end = (
                            torch.npu.Event(enable_timing=True),
                            torch.npu.Event(enable_timing=True),
                        )
                        start.record()
                        graph.replay()
                        end.record()
                        end.synchronize()
                        samples.append(start.elapsed_time(end) * 1000 / calls)
                    record = dict(
                        tp=tp,
                        dp=dp,
                        heads=heads,
                        case=case,
                        mode=mode,
                        rows=rows,
                        median_us=statistics.median(samples),
                        samples_us=samples,
                        library=str(op.kernel.library._name),
                    )
                    records.append(record)
                    print(json.dumps(record), flush=True)
                    del graph, launch, device, output
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"physical": args.physical, "records": records}, indent=2)
    )


if __name__ == "__main__":
    main()
