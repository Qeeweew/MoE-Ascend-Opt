"""FP8 dense-weight decode baseline; event spans are not device task times."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.ops.fp8_weight import FP8Weight


def main(args):
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(413232)
    op = FP8Weight(args.library)
    records = []
    for rows, cols in ((33, 257), (2304, 5120), (8192, 4096)):
        if args.rows and rows != args.rows:
            continue
        codes = torch.randint(0, 127, (rows, cols), dtype=torch.uint8)
        scales = torch.randint(
            115, 129, ((rows + 31) // 32, (cols + 31) // 32), dtype=torch.uint8
        )
        nc, ns = codes.npu(), scales.npu()
        out = torch.empty((rows, cols), dtype=torch.bfloat16, device="npu")
        for _ in range(3):
            op.convert(nc, ns, out=out)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            for _ in range(args.calls):
                op.convert(nc, ns, out=out)
        for _ in range(3):
            graph.replay()
        torch.npu.synchronize()
        samples = []
        for _ in range(args.rounds):
            start, end = (
                torch.npu.Event(enable_timing=True),
                torch.npu.Event(enable_timing=True),
            )
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1000 / args.calls)
        record = {
            "rows": rows,
            "cols": cols,
            "event_stream_span_us": statistics.median(samples),
            "samples_us": samples,
            "graph_calls": args.calls,
            "payload_bytes_including_bf16_output": codes.numel() * 3 + scales.numel(),
        }
        if not args.profile_only:
            loader = []
            for _ in range(5):
                began = time.perf_counter_ns()
                op.load_cpu(
                    codes, scales, out=out, chunk_rows=256, staging_bytes=2 << 20
                )
                loader.append((time.perf_counter_ns() - began) / 1e6)
            record.update(
                {
                    "cpu_loader_wall_ms": statistics.median(loader),
                    "loader_samples_ms": loader,
                    "loader": op.last_load,
                    "source": "already resident CPU compressed data",
                }
            )
        records.append(record)
        print(json.dumps(record), flush=True)
        del graph
    if args.output:
        path = args.library.resolve()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "library": str(path),
                    "library_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "metric": "NPU event Graph stream span / calls; loader wall includes CPU submit, H2D, decode and final sync",
                    "cases": records,
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--rows", type=int)
    parser.add_argument("--calls", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--output", type=Path)
    main(parser.parse_args())
