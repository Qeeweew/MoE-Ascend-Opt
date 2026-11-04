"""Native two-launch schedule eager/Graph intervals; not single task timing."""

# ruff: noqa: E402 - check exclusive device availability before Torch bootstrap
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

_HEALTH = (
    subprocess.check_output(["npu-smi", "info"], text=True)
    if __name__ == "__main__"
    else None
)

import torch
import torch_npu  # noqa: F401
from deepseek_v4_1_kernels.ops.dspark_schedule import DSparkSchedule
from deepseek_v4_1_kernels.tests.references.dspark import (
    ROOT,
    load_official,
    ranking_oracle,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical", type=int, default=2)
    p.add_argument(
        "--library",
        type=Path,
        default=ROOT / "build/dspark-schedule-agent/libdsv41_kernels.so",
    )
    p.add_argument("--requests", type=int, nargs="+", default=(1, 6, 33, 257, 1024))
    p.add_argument("--replays", type=int, default=10)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument(
        "--output",
        type=Path,
        default=ROOT / "benchmarks/results/dspark_schedule_native_910b3_20261026.json",
    )
    a = p.parse_args()
    assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(a.physical)
    health = _HEALTH or subprocess.check_output(["npu-smi", "info"], text=True)
    assert (
        health.count("OK") >= 8
        and f"No running processes found in NPU {a.physical}" in health
    ), health
    assert a.replays > 0 and a.rounds > 0 and min(a.requests) > 0
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(4)
    torch.manual_seed(3836)
    scope = load_official()
    cfg = scope["DSparkScheduleConfig"](gamma=6)
    op = DSparkSchedule(library=a.library)
    records = []
    for b in a.requests:
        confidence = torch.rand(b, 6, device="npu")
        budget = b * 3
        survival = torch.empty(op.workspace_shape(b, 6), device="npu")
        result = torch.empty(b, dtype=torch.int32, device="npu")
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())

        def call():
            return op(confidence, budget, survival=survival, out=result)

        with torch.npu.stream(stream):
            for _ in range(3):
                call()
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            call()
        for mode in ("eager", "graph"):
            events, walls = [], []
            for _ in range(a.rounds):
                begin, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
                with torch.npu.stream(stream):
                    begin.record()
                    start = time.perf_counter_ns()
                    for _ in range(a.replays):
                        if mode == "eager":
                            call()
                        else:
                            graph.replay()
                    end.record()
                end.synchronize()
                walls.append((time.perf_counter_ns() - start) / (1000 * a.replays))
                events.append(begin.elapsed_time(end) * 1000 / a.replays)
            reference = ranking_oracle(
                scope["compute_sort_survival"](confidence).cpu(), budget, cfg
            )
            torch.testing.assert_close(result.cpu(), reference, atol=0, rtol=0)
            record = {
                "mode": mode,
                "requests": b,
                "gamma": 6,
                "budget": budget,
                "event_span_us": statistics.median(events),
                "host_wall_us": statistics.median(walls),
                "event_samples_us": events,
                "host_samples_us": walls,
                "status": "passed",
            }
            records.append(record)
            print(json.dumps(record), flush=True)
        del graph
    report = {
        "physical_device": a.physical,
        "operator": "native two-launch DSparkSchedule",
        "scope": "prepare+rank/count/clamp and dispatch; preallocated workspace/output; excludes model, transfers and confidence producer",
        "is_single_device_task": False,
        "iterations_per_interval": a.replays,
        "rounds": a.rounds,
        "rank_complexity": "O((requests*min(gamma,max_len))^2), vector scans",
        "source_sha256": hashlib.sha256(
            (ROOT / "native/dspark_schedule/dspark_schedule.asc").read_bytes()
        ).hexdigest(),
        "library": str(a.library.resolve()),
        "library_sha256": hashlib.sha256(a.library.read_bytes()).hexdigest(),
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cases": records,
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
