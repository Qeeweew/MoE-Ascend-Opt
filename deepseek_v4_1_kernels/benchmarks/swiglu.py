"""Matched SwiGLU libraries: Graph device tasks or msprof op eager replay.

Both libraries use the same inputs/output. Bandwidth counts two 16-bit inputs
and one 16-bit output (6*M*D bytes); it is useful GM throughput, not HBM PMU.
Explicit offline builds belong in separate immutable directories.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from statistics import median


def summarize(records, peak_gb_s):
    groups = defaultdict(list)
    for record in records:
        groups[record["rows"], record["variant"]].append(record)
    result = []
    for rows in sorted({r["rows"] for r in records}):
        point = {"rows": rows}
        for variant in ("baseline", "current"):
            samples = groups[rows, variant]
            times = [r["task_us"] for r in samples]
            duration = median(times)
            bandwidth = samples[0]["bytes"] / duration / 1000
            point[variant] = dict(
                median_us=duration,
                min_us=min(times),
                max_us=max(times),
                samples=len(times),
                round_medians_us=[
                    median(r["task_us"] for r in samples if r["round"] == trial)
                    for trial in sorted({r["round"] for r in samples})
                ],
                useful_GB_s=bandwidth,
                useful_peak_pct=100 * bandwidth / peak_gb_s,
            )
        point["speedup"] = (
            point["baseline"]["median_us"] / point["current"]["median_us"]
        )
        result.append(point)
    return result


def finish(report, output):
    report["summary"] = summarize(report["records"], report["peak_GB_s"])
    (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2), flush=True)


def pmu_summary(args):
    from deepseek_v4_1_kernels.benchmarks.w8a8_pmu import summarize as read_pmu

    report = json.loads((args.output / "workload.json").read_text())
    samples = read_pmu(args.pmu_summary)
    by_name, offsets = defaultdict(list), defaultdict(int)
    for sample in samples:
        by_name[sample["basic"][0]["Op Name"]].append(sample)
    for group in by_name.values():
        group.sort(key=lambda s: int(Path(s["directory"]).name))
    if len(samples) != len(report["records"]):
        raise ValueError("unmatched msprof op samples")
    for record in report["records"]:
        entry = (
            report["baseline_entry"]
            if record["variant"] == "baseline"
            else report["entry"]
        )
        sample = by_name[entry][offsets[entry]]
        offsets[entry] += 1
        (basic,) = sample["basic"]
        if basic["Op Name"] != entry:
            raise ValueError("unexpected profiled kernel")
        record.update(
            task_us=float(basic["Task Duration(us)"]),
            pmu_directory=sample["directory"],
        )
        memory = next(
            (v for k, v in sample["tables"].items() if k.startswith("Memory_")),
            None,
        )
        if memory is not None:
            aiv = memory["actors"]["aiv"]
            read = round(aiv["GM_to_UB_datas(KB)"]["sum"] * 1024)
            written = round(aiv["UB_to_GM_datas(KB)"]["sum"] * 1024)
            logical = record["bytes"] * 2 // 3, record["bytes"] // 3
            # On 910B, the 576-byte row fixture counts as 640 bytes per DMA.
            # Keep this observed 128-byte accounting separate from the ASC's
            # exact logical transfer and from physical HBM transactions.
            row_counted = ((2 * report["d"] + 127) // 128) * 128
            rounded = 2 * record["rows"] * row_counted, record["rows"] * row_counted
            if (read, written) not in (logical, rounded):
                raise ValueError("unexpected PMU GM counts for row transfers")
            record.update(
                pmu_read_bytes=read,
                pmu_write_bytes=written,
                pmu_matches_logical_bytes=(read, written) == logical,
                pmu_to_payload_ratio=(read + written) / record["bytes"],
                pmu_counted_GB_s=(read + written) / record["task_us"] / 1000,
            )
        l2 = next(
            (v for k, v in sample["tables"].items() if k.startswith("L2Cache_")),
            None,
        )
        if l2 is not None:
            aiv = l2["actors"]["aiv"]
            counts = [
                sum(
                    aiv[f"aiv_r{i}_read_cache_{kind}"]["mean"]
                    * aiv[f"aiv_r{i}_read_cache_{kind}"]["count"]
                    for i in (0, 1)
                )
                for kind in ("hit", "miss_allocate")
            ]
            record["aiv_L2_read_hit_pct"] = 100 * counts[0] / sum(counts)
    report["pmu"] = samples
    finish(report, args.output)


def run(args):
    if min(*args.tokens, args.samples, args.rounds, args.peak_gb_s) <= 0:
        raise ValueError("positive tokens, samples, rounds and peak required")
    from ascendflow.device import health_snapshot

    args.output.mkdir(parents=True, exist_ok=False)
    health = health_snapshot(args.physical, args.output)
    import torch
    import torch_npu  # noqa: F401
    from ascendflow import TorchRuntime, load_kernel
    from deepseek_v4_1_kernels.benchmarks.op_replay import kernel_replay_boundaries
    from torch_npu.profiler import ProfilerActivity, profile, tensorboard_trace_handler

    torch.npu.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(352)
    records = []
    report = dict(
        health=health,
        entry=args.entry,
        baseline_entry=args.baseline_entry or args.entry,
        peak_GB_s=args.peak_gb_s,
        timing="msprof op eager tasks" if args.eager else "Graph device tasks",
        traffic="6*M*D useful GM bytes; not physical HBM traffic or PMU utilization",
        included="input reads, FP32 UB arithmetic, 16-bit output write",
        excluded="allocation, JIT/build, input generation, host submission, transfers",
        cache="same addresses, repeated calls, no eviction; msprof kernel replay can alter L2 residency",
        libraries={
            name: dict(
                path=str(path.resolve()),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                asc_sha256=hashlib.sha256(
                    path.with_suffix(".asc").read_bytes()
                ).hexdigest(),
                compilation=json.loads(path.with_suffix(".compile.json").read_text()),
            )
            for name, path in (("baseline", args.baseline), ("current", args.library))
        },
        records=records,
    )
    with TorchRuntime() as runtime:
        boundary = kernel_replay_boundaries(runtime) if args.eager else nullcontext()
        with boundary:
            kernels = {
                name: load_kernel(
                    path,
                    (args.baseline_entry or args.entry)
                    if name == "baseline"
                    else args.entry,
                    runtime=runtime,
                )
                for name, path in (
                    ("baseline", args.baseline),
                    ("current", args.library),
                )
            }
            spec = {t["name"]: t for t in kernels["current"].metadata["tensors"]}
            if any(
                kernels["baseline"].metadata[key] != kernels["current"].metadata[key]
                for key in ("tensors", "parameters", "kind", "groups", "workspace")
            ):
                raise ValueError("matched tensor and launch contracts required")
            d = spec["Y"]["shape"][1]
            dtype = {"f16": torch.float16, "bf16": torch.bfloat16}[spec["Y"]["dtype"]]
            report.update(
                d=d, dtype=spec["Y"]["dtype"], metadata=kernels["current"].metadata
            )
            for rows in args.tokens:
                packed = "GateUp" in spec
                x = (
                    torch.randn(
                        (rows, 2 * d if packed else d), device="npu", dtype=dtype
                    )
                    * 15
                )
                up = None if packed else torch.randn_like(x) * 15
                out = torch.empty((rows, d), device="npu", dtype=dtype)
                inputs = {"GateUp": x} if packed else {"Gate": x, "Up": up}
                calls = {
                    name: kernel.bind(**inputs, Y=out)
                    for name, kernel in kernels.items()
                }
                # Independent CPU FP32 expression, including both clamp boundaries.
                selected = torch.linspace(0, rows - 1, min(rows, 17)).long().tolist()
                source = x[selected].cpu().float()
                g, u = (
                    source.chunk(2, -1)
                    if packed
                    else (source, up[selected].cpu().float())
                )
                g = g.clamp(max=10)
                e = torch.exp(-g.abs())
                sigmoid = torch.where(g >= 0, 1 / (1 + e), e / (1 + e))
                expected = (g * sigmoid * u.clamp(-10, 10)).to(dtype)

                def check():
                    torch.testing.assert_close(
                        out[selected].cpu(),
                        expected,
                        rtol=0.001 if dtype == torch.float16 else 0.008,
                        atol=2e-6 if dtype == torch.float16 else 1e-4,
                    )

                torch.npu.synchronize()
                graphs = {}
                if not args.eager:
                    for name, call in calls.items():
                        call()
                        torch.npu.synchronize()
                        check()
                        graph = torch.npu.NPUGraph()
                        with torch.npu.graph(graph):
                            call()
                        graphs[name] = graph
                        for _ in range(5):
                            graph.replay()
                    torch.npu.synchronize()
                trace = args.output / f"M{rows}"
                timing = (
                    nullcontext()
                    if args.eager
                    else profile(
                        activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
                        on_trace_ready=tensorboard_trace_handler(str(trace)),
                    )
                )
                start = len(records)
                with timing:
                    for trial in range(args.rounds):
                        for sample in range(args.samples):
                            order = (
                                ("baseline", "current")
                                if (trial + sample) % 2 == 0
                                else ("current", "baseline")
                            )
                            for name in order:
                                (calls[name] if args.eager else graphs[name].replay)()
                                if args.eager:
                                    check()
                                records.append(
                                    dict(
                                        rows=rows,
                                        variant=name,
                                        round=trial,
                                        sample=sample,
                                        bytes=6 * rows * d,
                                    )
                                )
                    torch.npu.synchronize()
                check()
                if not args.eager:
                    (file,) = trace.rglob("task_time.csv")
                    with file.open() as stream:
                        tasks = [
                            t
                            for t in csv.DictReader(stream)
                            if t["kernel_name"]
                            in {args.entry, args.baseline_entry or args.entry}
                        ]
                    tasks.sort(key=lambda t: float(t["task_start(us)"].strip()))
                    if len(tasks) != len(records) - start:
                        raise ValueError("unmatched Graph tasks")
                    for record, task in zip(records[start:], tasks):
                        entry = (
                            args.baseline_entry or args.entry
                            if record["variant"] == "baseline"
                            else args.entry
                        )
                        if task["kernel_name"] != entry:
                            raise ValueError(
                                "Graph task order differs from launch order"
                            )
                        record["task_us"] = float(task["task_time(us)"])
                print(f"checked/profiled {args.entry} D={d} M={rows}", flush=True)
    (args.output / "workload.json").write_text(json.dumps(report, indent=2) + "\n")
    if not args.eager:
        finish(report, args.output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical", type=int)
    p.add_argument("--library", type=Path)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--entry", default="clipped_swiglu_packed")
    p.add_argument("--baseline-entry", help="old entry when comparing a renamed kernel")
    p.add_argument(
        "--tokens", nargs="+", type=int, default=[6, 36, 512, 2048, 8192, 32768, 65536]
    )
    p.add_argument("--samples", type=int, default=20)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--peak-gb-s", type=float, default=1600)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--eager",
        action="store_true",
        help="msprof op workload; no Graph/profiler wrapper",
    )
    p.add_argument(
        "--pmu-summary", type=Path, help="summarize external msprof op captures"
    )
    a = p.parse_args()
    if not a.pmu_summary and (
        a.library is None or a.baseline is None or a.physical is None
    ):
        p.error("--physical, --library and --baseline required for workload")
    pmu_summary(a) if a.pmu_summary else run(a)


if __name__ == "__main__":
    main()
