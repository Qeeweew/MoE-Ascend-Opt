"""Matched top-k/bucketing with fused metadata versus a separate AICPU task."""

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
    from deepseek_v4_1_kernels.ops.router import Router
    from torch_npu.profiler import ProfilerActivity, profile, tensorboard_trace_handler

    torch.npu.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(991)
    router = Router(library_dir=args.library_dir)
    results, task_checks = [], []
    for e in (128, 384):
        k = 3 if e == 128 else 6
        for rows in args.rows:
            x = torch.randn((rows, e), device="npu:0")
            bias = torch.randn(e, device="npu:0") * 0.1
            outputs = dict(
                ids_out=x.new_empty((rows, k), dtype=torch.int32),
                weights_out=x.new_empty((rows, k)),
                counts_out=x.new_empty((e,), dtype=torch.int32),
                offsets_out=x.new_empty((e + 1,), dtype=torch.int64),
                order_out=x.new_empty((rows * k,), dtype=torch.int64),
                workspace=router.workspace(x),
            )
            metadata = x.new_empty((4 * (e + 1),), dtype=torch.int64)

            def topk():
                router(
                    x,
                    bias,
                    ids_out=outputs["ids_out"],
                    weights_out=outputs["weights_out"],
                )

            def buckets():
                return router.route(x, bias, **outputs)

            def separate():
                buckets()
                torch.ops.dsv41.grouped_gemm_metadata(
                    outputs["offsets_out"][1:], metadata, rows * k
                )

            def fused():
                return router.grouped(x, bias, metadata_out=metadata, **outputs)

            separate()
            expected = {
                name: value.clone()
                for name, value in outputs.items()
                if name != "workspace"
            }
            expected_metadata = metadata.clone()
            fused()
            for name, value in expected.items():
                assert torch.equal(value, outputs[name]), name
            valid = 4 * (int(metadata[0].cpu()) + 1)
            assert torch.equal(metadata[:valid], expected_metadata[:valid])
            calls = {
                "topk": topk,
                "buckets": buckets,
                "separate_aicpu": separate,
                "fused": fused,
            }

            if rows in (6, 33):
                directory = args.output / f"tasks-{e}-{rows}"
                with profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
                    on_trace_ready=tensorboard_trace_handler(str(directory)),
                ):
                    fused()
                    torch.npu.synchronize()
                files = list(directory.rglob("task_time.csv"))
                assert len(files) == 1, files
                tasks = list(csv.DictReader(files[0].open()))
                assert len(tasks) == (1 if rows <= 8 else 3), tasks
                assert not any(
                    "aicpu" in task["kernel_type"].lower() for task in tasks
                ), tasks
                task_checks.append(
                    {
                        "experts": e,
                        "rows": rows,
                        "count": len(tasks),
                        "csv": str(files[0]),
                    }
                )

            graphs = {}
            stream = torch.npu.Stream()
            for name, call in calls.items():
                with torch.npu.stream(stream):
                    call()
                    stream.synchronize()
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph, stream=stream):
                        for _ in range(args.nodes):
                            call()
                graphs[name] = graph
                for _ in range(3):
                    graph.replay()
            torch.npu.synchronize()
            trials = []
            for trial in range(3):
                events = []
                names = list(graphs)
                for repeat in range(args.repeats):
                    for name in names if (trial + repeat) % 2 == 0 else names[::-1]:
                        start, stop = (
                            torch.npu.Event(enable_timing=True) for _ in range(2)
                        )
                        start.record()
                        graphs[name].replay()
                        stop.record()
                        events.append((name, start, stop))
                torch.npu.synchronize()
                samples = {name: [] for name in names}
                for name, start, stop in events:
                    samples[name].append(start.elapsed_time(stop) * 1000 / args.nodes)
                trials.append(
                    {
                        name: {"median_us": median(values), "samples_us": values}
                        for name, values in samples.items()
                    }
                )
            result = {"experts": e, "tokens": rows, "trials": trials}
            result.update(
                {
                    name + "_us": median(t[name]["median_us"] for t in trials)
                    for name in calls
                }
            )
            result["ratio_to_separate"] = (
                result["fused_us"] / result["separate_aicpu_us"]
            )
            results.append(result)
            print(
                {key: value for key, value in result.items() if key != "trials"},
                flush=True,
            )
    record = {
        "health": health,
        "native": str((args.library_dir / "libdsv41_kernels.so").resolve()),
        "scope": "Graph event span / routing calls, includes top-k, counts, offsets, stable buckets and metadata; topk/buckets controls intentionally omit metadata; excludes gate projection and GEMM",
        "nodes": args.nodes,
        "repeats": args.repeats,
        "task_checks": task_checks,
        "cases": results,
    }
    (args.output / "result.json").write_text(json.dumps(record, indent=2) + "\n")
    assert all(
        t["fused"]["median_us"] <= t["separate_aicpu"]["median_us"]
        for r in results
        for t in r["trials"]
    ), "fused metadata slower than separate AICPU preparation"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", required=True, type=int)
    parser.add_argument("--library-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--rows", nargs="+", type=int, default=[1, 6, 8, 9, 33, 129, 2048, 8192, 32768]
    )
    parser.add_argument("--nodes", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if min(args.rows + [args.nodes, args.repeats]) < 1:
        parser.error("positive rows/nodes/repeats required")
    run(args)
