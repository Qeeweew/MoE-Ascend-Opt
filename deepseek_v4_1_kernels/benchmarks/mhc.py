"""Qualified mHC baseline: event Graph spans; use msprof for device tasks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from ascendflow import TorchRuntime

from deepseek_v4_1_kernels.ops.mhc import MHC
from deepseek_v4_1_kernels.tests.references.mhc import data


def benchmark_case(op, args, m, generator):
    records = []
    r, fn, scale, base, previous, weight, x = [v.npu() for v in data(m, generator)]
    weights = [fn] + [fn.clone() for _ in range(args.weight_copies - 1)]
    workspace = op.workspace(r)
    input = torch.empty((m, 5120), dtype=torch.bfloat16, device="npu")
    updated = torch.empty_like(r)
    head = torch.empty_like(input)

    def stats(index=0):
        return op.stats(
            r, weights[index % len(weights)], scale, base, workspace=workspace
        )

    def project(index=0):
        op._project(
            r, weights[index % len(weights)], workspace.projection, workspace.square_sum
        )

    def reduce_stats(index=0):
        op.stats_kernel(
            Projection=workspace.projection,
            SquareSum=workspace.square_sum,
            Scale=scale,
            Base=base,
            Pre=workspace.triplet.pre,
            Post=workspace.triplet.post,
            Comb=workspace.triplet.comb,
        )

    def stats_post(index=0):
        return op.stats_post(
            x,
            r,
            weights[index % len(weights)],
            scale,
            base,
            workspace=workspace,
            out=updated,
        )

    def combine(index=0):
        return op.combine(r, previous, weight, out=input)

    def post(index=0):
        return op.post(
            x, r, workspace.triplet.post, workspace.triplet.comb, out=updated
        )

    def final_head(index=0):
        return op.head(updated, workspace.triplet.pre, weight, out=head)

    def post_combine(index=0):
        return op.post_combine(
            x,
            r,
            workspace.triplet.pre,
            workspace.triplet.post,
            workspace.triplet.comb,
            weight,
            updated=updated,
            out=head,
        )

    def chain(index=0):
        stats(index)
        combine()
        post()
        final_head()

    def fused_chain(index=0):
        stats(index)
        combine()
        post_combine()

    def tiled_chain(index=0):
        combine()
        stats_post(index)
        final_head()

    for _ in range(3):
        chain()
    torch.npu.synchronize()
    for name, function in (
        ("project", project),
        ("stats", stats),
        ("reduce_stats", reduce_stats),
        ("stats_post", stats_post),
        ("combine_norm", combine),
        ("post", post),
        ("post_combine_norm", post_combine),
        ("head", final_head),
        ("chain", chain),
        ("fused_chain", fused_chain),
        ("tiled_chain", tiled_chain),
    ):
        if args.only not in ("all", name):
            continue
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            for index in range(args.calls):
                function(index)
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
            "k_splits": op.k_splits(m),
            "event_stream_span_us_per_call": statistics.median(samples),
            "samples_us": samples,
            "calls_per_graph": args.calls,
            "weight_copies": args.weight_copies,
            "projection_policy": "vector" if m <= 8 else "cube",
            "kernel_tasks_per_call": {
                "project": 1,
                "stats": 2,
                "stats_post": 2,
                "chain": 5,
                "fused_chain": 4,
                "tiled_chain": 4,
            }.get(name, 1),
        }
        if name == "project":
            useful_flops = 2 * m * 20480 * 24
            padded_rows = (m + op.BM - 1) // op.BM * op.BM
            record.update(
                useful_flops=useful_flops,
                useful_TFLOPS=useful_flops / (statistics.median(samples) * 1e6),
                padded_flops=useful_flops if m <= 8 else 2 * padded_rows * 20480 * 32,
                workspace_bytes=sum(
                    v.nbytes
                    for v in (
                        workspace.projection,
                        workspace.square_sum,
                        *workspace.triplet,
                    )
                    if v is not None
                ),
                ring_workspace_bytes=sum(
                    v.nbytes for buffers in op._rings.values() for v in buffers
                ),
                initializes_all_output=True,
                separate_output_clear=False,
            )
        records.append(record)
        print(json.dumps(record), flush=True)
        del graph
    return records


def main(args):
    if min(args.tokens) < 1 or min(args.calls, args.rounds, args.weight_copies) < 1:
        raise ValueError("positive tokens, calls, rounds and weight-copies required")
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(41417)
    records = []
    with TorchRuntime() as runtime:
        op = MHC(runtime)
        for m in args.tokens:
            records.extend(benchmark_case(op, args, m, generator))
    identities = {}
    kernels = (
        op.project_kernel,
        op.vector_project_kernel,
        op.combine_kernel,
        op.post_kernel,
        op.post_combine_kernel,
        op.collapse_kernel,
        op.stats_kernel,
        op.stats_post_kernel,
    )
    for kernel in kernels:
        entry = kernel.name
        library = Path(kernel.library._name).resolve()
        asc = library.with_suffix(".asc")
        identities[entry] = {
            "library": str(library),
            "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
            "asc_sha256": hashlib.sha256(asc.read_bytes()).hexdigest()
            if asc.exists()
            else None,
        }
        verification = library.with_name("verification.json")
        if verification.is_file():
            identities[entry]["workspace"] = json.loads(verification.read_text()).get(
                "workspace"
            )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "metric": "NPU event Graph stream span / calls, not profiler task time",
                    "cache": "fixed inputs; cycle through weight-copies distinct Fn buffers",
                    "physical_device": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
                    "projection": "IEEE FP32 vector for M1..8, Cube/AIV otherwise",
                    "identities": identities,
                    "cases": records,
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 6, 8, 33, 257])
    parser.add_argument("--calls", type=int, default=16)
    parser.add_argument("--weight-copies", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument(
        "--only",
        choices=[
            "all",
            "project",
            "stats",
            "reduce_stats",
            "stats_post",
            "combine_norm",
            "post",
            "post_combine_norm",
            "head",
            "chain",
            "fused_chain",
            "tiled_chain",
        ],
        default="all",
    )
    parser.add_argument("--output", type=Path)
    main(parser.parse_args())
