"""Qualified mHC baseline: event Graph spans; use msprof for device tasks."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from ascendflow.runtime.torch import TorchRuntime

from deepseek_v4_1_kernels.ops.mhc import MHC
from deepseek_v4_1_kernels.tests.references.mhc import data


def main(args):
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(41417)
    records = []
    with TorchRuntime() as runtime:
        op = MHC(runtime, args.artifacts, native_library=args.native_library)
        for m in args.tokens:
            r, fn, scale, base, previous, weight, x = [
                v.npu() for v in data(m, generator)
            ]
            workspace = op.workspace(r)
            input = torch.empty((m, 5120), dtype=torch.bfloat16, device="npu")
            updated = torch.empty_like(r)
            head = torch.empty_like(input)

            def stats():
                return op.stats(r, fn, scale, base, workspace=workspace)

            def combine():
                return op.combine(r, previous, weight, out=input)

            def post():
                return op.post(
                    x, r, workspace.triplet.post, workspace.triplet.comb, out=updated
                )

            def final_head():
                return op.head(updated, workspace.triplet.pre, weight, out=head)

            def chain():
                stats()
                combine()
                post()
                final_head()

            for _ in range(3):
                chain()
            torch.npu.synchronize()
            for name, function in (
                ("stats", stats),
                ("combine_norm", combine),
                ("post", post),
                ("head", final_head),
                ("chain", chain),
            ):
                if args.only not in ("all", name):
                    continue
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    for _ in range(args.calls):
                        function()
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
                    "operator": name,
                    "tokens": m,
                    "event_stream_span_us_per_call": statistics.median(samples),
                    "samples_us": samples,
                    "calls_per_graph": args.calls,
                    "kernel_tasks_per_call": {"stats": 2, "chain": 5}.get(name, 1),
                }
                records.append(record)
                print(json.dumps(record), flush=True)
                del graph
    identities = {}
    for entry in ("mhc_project", "mhc_combine_norm", "mhc_post"):
        library = (args.artifacts / entry / f"{entry}.so").resolve()
        asc = library.with_suffix(".asc")
        identities[entry] = {
            "library": str(library),
            "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
            "asc_sha256": hashlib.sha256(asc.read_bytes()).hexdigest()
            if asc.exists()
            else None,
        }
    native = args.native_library.resolve()
    identities["sinkhorn"] = {
        "library": str(native),
        "library_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "metric": "NPU event Graph stream span / calls, not profiler task time",
                    "cache": "warm standalone weights; fixed inputs",
                    "identities": identities,
                    "cases": records,
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--native-library", type=Path, required=True)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 6, 8, 33, 257])
    parser.add_argument("--calls", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument(
        "--only",
        choices=["all", "stats", "combine_norm", "post", "head", "chain"],
        default="all",
    )
    parser.add_argument("--output", type=Path)
    main(parser.parse_args())
