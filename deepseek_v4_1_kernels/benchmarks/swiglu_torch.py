"""FP16 fused activation versus the former Torch FP32 conversion chain."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median


def run(args):
    from ascendflow.device import health_snapshot

    args.output.mkdir(parents=True, exist_ok=False)
    health = health_snapshot(args.physical, args.output)
    import torch
    import torch_npu  # noqa: F401
    from ascendflow import TorchRuntime
    from torch_npu.profiler import ProfilerActivity, profile, tensorboard_trace_handler

    torch.npu.set_device(0)
    torch.set_num_threads(1)
    records = []
    with TorchRuntime() as runtime:
        kernel = runtime.kernel(args.library, "clipped_swiglu_packed")
        d = next(t for t in kernel.metadata["tensors"] if t["name"] == "Y")["shape"][1]
        for rows in (6, 36, 512, 2048, 8192, 32768):
            gu = torch.randn((rows, 2 * d), dtype=torch.float16, device="npu:0") * 8
            out = torch.empty((rows, d), dtype=torch.float16, device="npu:0")
            fused = kernel.bind(GateUp=gu, Y=out)

            def baseline():
                gate, up = gu.chunk(2, dim=-1)
                value = torch.nn.functional.silu(
                    gate.float().clamp(max=10)
                ) * up.float().clamp(-10, 10)
                out.copy_(value)

            baseline()
            expected = out.clone()
            fused()
            torch.testing.assert_close(out, expected, rtol=0.001, atol=2e-6)
            if rows == 36:
                directory = args.output / "tasks"
                with profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
                    on_trace_ready=tensorboard_trace_handler(str(directory)),
                ):
                    fused()
                    torch.npu.synchronize()
                tasks = list(
                    csv.DictReader(next(directory.rglob("task_time.csv")).open())
                )
                assert len(tasks) == 1 and tasks[0]["kernel_name"] == "clipped_swiglu_packed", (
                    tasks
                )
            nodes = 16 if rows <= 2048 else 1
            graphs = {}
            for name, call in (("torch", baseline), ("fused", fused)):
                stream = torch.npu.Stream()
                with torch.npu.stream(stream):
                    call()
                    stream.synchronize()
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph, stream=stream):
                        for _ in range(nodes):
                            call()
                graphs[name] = graph
                for _ in range(5):
                    graph.replay()
            torch.npu.synchronize()
            trials = []
            for trial in range(3):
                events = []
                for repeat in range(30):
                    for name in (
                        ("torch", "fused")
                        if (trial + repeat) % 2 == 0
                        else ("fused", "torch")
                    ):
                        start, stop = (
                            torch.npu.Event(enable_timing=True) for _ in range(2)
                        )
                        start.record()
                        graphs[name].replay()
                        stop.record()
                        events.append((name, start, stop))
                torch.npu.synchronize()
                samples = {"torch": [], "fused": []}
                for name, start, stop in events:
                    samples[name].append(start.elapsed_time(stop) * 1000 / nodes)
                trials.append(
                    {
                        name: {"median_us": median(values), "samples_us": values}
                        for name, values in samples.items()
                    }
                )
            record = {"rows": rows, "d": d, "nodes": nodes, "trials": trials}
            record.update(
                {
                    name + "_us": median(t[name]["median_us"] for t in trials)
                    for name in ("torch", "fused")
                }
            )
            record["speedup"] = record["torch_us"] / record["fused_us"]
            records.append(record)
            print(
                {key: value for key, value in record.items() if key != "trials"},
                flush=True,
            )
    (args.output / "result.json").write_text(
        json.dumps(
            {
                "health": health,
                "scope": "Graph device-event span per activation call, same FP16 input/output addresses; former Torch chain includes FP32 conversions/clamps/SiLU/multiply/copy; fused has only FP16 GM operands",
                "cases": records,
            },
            indent=2,
        )
        + "\n"
    )
    assert all(
        t["fused"]["median_us"] <= t["torch"]["median_us"]
        for r in records
        for t in r["trials"]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument(
        "--library",
        type=Path,
        default=Path(
            "deepseek_v4_1_kernels/build/af/clipped_swiglu_packed/f16/2304/clipped_swiglu_packed.so"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
