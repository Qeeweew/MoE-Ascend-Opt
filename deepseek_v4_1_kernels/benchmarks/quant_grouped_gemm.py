"""Cold, matched AscendFlow/native GMM comparison using msprof device tasks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import statistics
from contextlib import nullcontext
from pathlib import Path

import numpy as np


def panel_weight_traffic(counts, k, n, bm, params):
    """Include scale groups shared by the two AIVs at an unaligned K split."""
    from deepseek_v4_1_kernels.benchmarks.int4_grouped_gemm import weight_traffic

    result = weight_traffic(counts, k, n, bm)
    sk, bn = params["STEP_K"], params["BN"]
    width = params.get("PACK_N", min(bn, 128))
    parts = bn // width
    split_n = parts % 2 == 0
    rows = sk if split_n else sk // 2
    local_parts = parts // 2 if split_n else parts
    issued_scales = (
        result["expert_tile_visits"]
        * (k // sk)
        * (n // bn)
        * 2
        * local_parts
        * math.ceil(rows / 32)
        * width
        * 2
    )
    result.update(
        issued_scale_bytes=issued_scales,
        issued_weight_bytes=result["issued_code_bytes"] + issued_scales,
    )
    return result


def workload(args):
    if args.samples < 2 or args.samples % 2 or args.graph_nodes < 1:
        raise ValueError(
            "positive even sample count and positive Graph node count required"
        )
    if (
        os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != str(args.physical)
        or os.environ.get("ASCEND_DEVICE_ID") != "0"
    ):
        raise ValueError("explicit physical-to-logical-zero device mapping required")
    args.output.mkdir(parents=True, exist_ok=False)
    from ascendflow.device import health_snapshot

    health = health_snapshot(args.physical, args.output)
    import torch
    import torch_npu  # noqa: F401
    from ascendflow import TorchRuntime
    from deepseek_v4_1_kernels.benchmarks.int4_gemm import matched_weights
    from deepseek_v4_1_kernels.benchmarks.int4_grouped_gemm import (
        library_identity,
    )
    from deepseek_v4_1_kernels.benchmarks.op_replay import kernel_replay_boundaries
    from deepseek_v4_1_kernels.ops.int4 import Int4GroupedGemm
    from deepseek_v4_1_kernels.ops.mxfp4_grouped_gemm import MXFP4GroupedGemm
    from deepseek_v4_1_kernels.ops.quant_grouped_gemm import (
        NativeGroupedGemm,
        mxfp4_fp16_scales_enabled,
    )
    from deepseek_v4_1_kernels.paths import native_library_path

    torch.set_num_threads(4)
    if not mxfp4_fp16_scales_enabled():
        raise RuntimeError(
            "Matched FP16-scale comparison requires a reference library built with "
            "--enable-mxfp4-fp16-scales; select it with DSV41_NATIVE_DIR"
        )
    torch.npu.set_device(0)
    identities, records = {}, []
    report = dict(
        status="running",
        health=health,
        records=records,
        identities=identities,
        peak_fp16_TFLOPS=294.912,
        timing="msprof op device task",
        included="GEMM: compressed weight/scale loads, decode, panel workspace, A/C, Cube",
        excluded="packing, JIT, transfers, route plans, eviction, activation, communication",
        mean_rows=f"valid rows / {args.mean} experts, identical hints for both backends",
    )
    if args.graph:
        report.update(
            timing=f"NPU events around {args.graph_nodes} serial bound calls in one Graph replay, per-call mean",
            included="complete bound GEMM, including AscendFlow tile plans and Graph dispatch",
            excluded="packing, JIT, transfers, eviction, activation, communication",
            cache="512 MiB eviction before each replay; serial calls within a Graph can reuse L2; use main-kernel profiling for cold-weight bandwidth",
        )
    rng = np.random.default_rng(6551)
    with (
        TorchRuntime() as runtime,
        nullcontext() if args.graph else kernel_replay_boundaries(runtime),
    ):
        for k, n in args.shapes:
            natives = {
                fmt: NativeGroupedGemm(
                    k,
                    n,
                    experts=args.experts,
                    block_m=args.block_m,
                    weight_format=fmt,
                )
                for fmt in ("mxfp4", "int4")
            }
            params = natives["int4"].params
            k, n = params["K"], params["N"]
            ph, sh, weights = matched_weights(
                n, k, params["PANEL_K"], params.get("PACK_N", min(params["BN"], 128))
            )
            p, s = [
                torch.from_numpy(v).npu().expand(args.experts, -1).contiguous()
                for v in (ph, sh)
            ]
            eviction = torch.empty(512 * 1024**2, dtype=torch.uint8, device="npu:0")
            af = {
                fmt: cls(
                    runtime,
                    logical_k=k,
                    logical_n=n,
                    experts=args.experts,
                    metadata=True,
                    panel_k=params["PANEL_K"],
                )
                for fmt, cls in (("mxfp4", MXFP4GroupedGemm), ("int4", Int4GroupedGemm))
            }
            for rows, active in args.cases:
                if not 1 <= active <= min(rows, args.experts):
                    raise ValueError("active experts must fit rows and expert count")
                mean = rows / (active if args.mean == "active" else args.experts)
                counts = np.bincount(np.arange(rows) % active, minlength=args.experts)
                if args.distribution == "hot" and active > 1:
                    counts[:] = 0
                    counts[:active] = 1
                    rest = rows - active
                    counts[0] += rest * 9 // 10
                    for extra in range(rest - rest * 9 // 10):
                        counts[1 + extra % (active - 1)] += 1
                if args.placement != "prefix":
                    values = counts[:active].copy()
                    counts[:] = 0
                    ids = (
                        np.arange(args.experts - active, args.experts)
                        if args.placement == "tail"
                        else np.linspace(0, args.experts - 1, active, dtype=int)
                    )
                    counts[ids] = values
                begin, entries = 0, [active, rows, 0, 1]
                for expert, count in enumerate(counts):
                    if count:
                        entries += [expert, begin, int(count), 0]
                    begin += int(count)
                entries += [-1] * (4 * (args.experts + 1) - len(entries))
                routing = torch.tensor(
                    entries,
                    dtype=torch.int64,
                    device="npu:0",
                )
                source = (rng.standard_normal((rows, k)) * 0.125).astype(np.float16)
                x = torch.from_numpy(source).npu()
                out = x.new_empty((rows, n))
                selected = np.unique(np.linspace(0, rows - 1, min(rows, 7), dtype=int))
                selected_device = torch.tensor(
                    selected, dtype=torch.int64, device=x.device
                )
                expected = {
                    fmt: (
                        source[selected].astype(np.float64) @ w.astype(np.float64).T
                    ).astype(np.float16)
                    for fmt, w in weights.items()
                }
                invocations = {}
                for fmt in ("mxfp4", "int4"):
                    invocations["native", fmt] = natives[fmt].bind(
                        x,
                        p,
                        s,
                        routing,
                        out=out,
                        **(
                            {
                                "max_expert_rows": rows
                                if args.row_bound == "capacity"
                                else int(counts.max()),
                                "mean_expert_rows": mean,
                            }
                        ),
                    )
                    invocations["ascendflow", fmt] = af[fmt].bind(
                        x,
                        p,
                        s,
                        routing,
                        out=out,
                        max_expert_rows=rows
                        if args.row_bound == "capacity"
                        else int(counts.max()),
                        mean_expert_rows=mean,
                    )
                graphs = {}
                if args.graph:
                    stream = torch.npu.Stream()
                    stream.wait_stream(torch.npu.current_stream())
                    with torch.npu.stream(stream):
                        for key, invoke in invocations.items():
                            invoke()
                            stream.synchronize()
                            graph = torch.npu.NPUGraph()
                            with torch.npu.graph(graph, stream=stream):
                                for _ in range(args.graph_nodes):
                                    invoke()
                            graphs[key] = graph
                    stream.synchronize()
                # Hash immutable libraries once before sampling, outside both
                # backends' launch loops. The native extension contains all tiles.
                for (backend, fmt), invoke in invocations.items():
                    bm = invoke.block_m
                    key = f"{backend}:{fmt}:{k}:{n}:BM{bm}"
                    if key not in identities:
                        if backend == "native":
                            path = native_library_path()
                            identities[key] = dict(
                                library=str(path),
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                params=invoke.params,
                            )
                        else:
                            identities[key] = library_identity(af[fmt].variants[bm])
                (args.output / "workload.json").write_text(
                    json.dumps(report, indent=2) + "\n"
                )
                for sample in range(args.samples):
                    sequence = list(invocations)
                    if sample % 2:
                        sequence.reverse()
                    for backend, fmt in sequence:
                        invoke = invocations[backend, fmt]
                        bm = invoke.block_m
                        key = f"{backend}:{fmt}:{k}:{n}:BM{bm}"
                        ident = identities[key]
                        actual_params = ident[
                            "params" if backend == "native" else "constants"
                        ]
                        eviction.zero_()
                        if args.graph:
                            # Queue the events and Graph behind the cold-cache
                            # eviction, so CPU submission gaps do not enter the
                            # measured interval of a microsecond-scale GEMM.
                            start, end = (
                                torch.npu.Event(enable_timing=True) for _ in range(2)
                            )
                            start.record()
                            graphs[backend, fmt].replay()
                            end.record()
                        else:
                            torch.npu.synchronize()
                            invoke()
                        torch.npu.synchronize()
                        actual = out.index_select(0, selected_device).cpu().numpy()
                        np.testing.assert_allclose(
                            actual, expected[fmt], rtol=0.002, atol=0.002
                        )
                        record = dict(
                            backend=backend,
                            format=fmt,
                            k=k,
                            n=n,
                            rows=rows,
                            active=active,
                            distribution=args.distribution,
                            routing="metadata",
                            expert_rows=counts[counts > 0].tolist(),
                            active_expert_ids=np.flatnonzero(counts).tolist(),
                            sample=sample,
                            bm=bm,
                            bn=actual_params["BN"],
                            step_k=actual_params["STEP_K"],
                            identity=key,
                            reference_passed=True,
                            useful_flops=2 * rows * k * n,
                            **panel_weight_traffic(counts, k, n, bm, actual_params),
                        )
                        if args.graph:
                            duration_metrics(
                                record,
                                start.elapsed_time(end) * 1000 / args.graph_nodes,
                                report,
                            )
                        records.append(record)
                        print(json.dumps(record), flush=True)
                        (args.output / "workload.json").write_text(
                            json.dumps(report, indent=2) + "\n"
                        )
    report["status"] = "passed"
    if args.graph:
        report["summary"] = compare_records(report["records"])
    (args.output / "workload.json").write_text(json.dumps(report, indent=2) + "\n")


def summarize(args):
    report = json.loads((args.output / "workload.json").read_text())
    if report.get("status") != "passed":
        raise ValueError(
            "completed numerical workload required before profiling summary"
        )
    for identity in report.get("identities", {}).values():
        library = Path(identity["library"])
        if hashlib.sha256(library.read_bytes()).hexdigest() != identity["sha256"]:
            raise ValueError(f"profiled library changed: {library}")
    samples = []
    for file in args.profile.rglob("OpBasicInfo*.csv"):
        (row,) = csv.DictReader(file.open())
        samples.append((int(file.parent.name), file, row))
    samples.sort(key=lambda item: item[0])

    # Each tile/encoding symbol numbers profiler samples independently.
    # ABI 11 symbols shared both formats; those use the recorded launch order.
    runtime_groups = {}
    for sample in samples:
        tile = re.search(r"quant_grouped_gemm_bm(\d+)_bn(\d+)", sample[2]["Op Name"])
        if tile:
            encoding = re.search(
                r"WeightEncodingE([0-3])E|WeightEncoding::(Int4Fp16|Mxfp4\w+)",
                sample[2]["Op Name"],
            )
            fmt = None
            if encoding:
                value, word = encoding.groups()
                fmt = "int4" if value == "0" or word == "Int4Fp16" else "mxfp4"
            runtime_groups.setdefault((*map(int, tile.groups()), fmt), []).append(sample)
    assigned, runtime_ids = {}, set()
    for (bm, bn, fmt), values in runtime_groups.items():
        records = [
            r for r in report["records"]
            if r["backend"] == "native" and r["bm"] == bm and r["bn"] == bn
            and (fmt is None or r["format"] == fmt)
        ]
        if len(values) != len(records):
            raise ValueError(
                f"unmatched runtime samples for BM{bm}/BN{bn}: {len(values)} vs {len(records)}"
            )
        for record, sample in zip(records, values):
            assigned[id(record)] = sample
            runtime_ids.add(id(sample))
    samples = [s for s in samples if id(s) not in runtime_ids]

    def classify(sample):
        name = sample[2]["Op Name"]
        if "quant_grouped_gemm" in name:
            encoding = re.search(
                r"WeightEncodingE([0-3])E|WeightEncoding::(Int4Fp16|Mxfp4\w+)", name
            )
            if encoding:
                value, word = encoding.groups()
                return "native", "int4" if value == "0" or word == "Int4Fp16" else "mxfp4"
            # LongK and Int4 are separate template booleans; Int4 is the last.
            # Keep parsing older profiler captures that precede WeightEncoding.
            flags = re.findall(r"Lb([01])E|\b(true|false)\b", name)
            if not flags:
                raise ValueError(
                    f"missing native weight-format template argument: {name}"
                )
            bit, word = flags[-1]
            return "native", "int4" if bit == "1" or word == "true" else "mxfp4"
        return "ascendflow", "int4" if "int4" in name else "mxfp4"

    groups = {
        (b, f): [s for s in samples if classify(s) == (b, f)]
        for b in ("native", "ascendflow")
        for f in ("mxfp4", "int4")
    }
    for key, values in groups.items():
        expected = sum(
            (r["backend"], r["format"]) == key and id(r) not in assigned
            for r in report["records"]
        )
        if len(values) != expected:
            raise ValueError(
                f"unmatched profiler samples for {key}: {len(values)} vs {expected}"
            )
    offsets = {key: 0 for key in groups}
    for record in report["records"]:
        backend = record["backend"]
        key = backend, record["format"]
        if id(record) in assigned:
            _, file, row = assigned[id(record)]
        else:
            _, file, row = groups[key][offsets[key]]
            offsets[key] += 1
        us = float(row["Task Duration(us)"])
        duration_metrics(record, us, report)
        record.update(basic_csv=str(file.resolve()), kernel=row["Op Name"])
    if len(samples) + len(assigned) != len(report["records"]):
        raise ValueError("unmatched device tasks")
    report["summary"] = compare_records(report["records"])
    if any(args.profile.rglob("Memory*.csv")):
        from deepseek_v4_1_kernels.benchmarks.int4_grouped_gemm import (
            verify_pmu_weight_reads,
        )
        from deepseek_v4_1_kernels.benchmarks.w8a8_pmu import summarize as pmu_summary

        report["pmu"] = pmu_summary(args.profile)
        verify_pmu_weight_reads(report)
    (args.output / "profile.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))


def duration_metrics(record, us, report):
    record.update(
        task_us=us,
        unique_weight_GB_s=record["unique_weight_bytes"] / us / 1000,
        issued_weight_GB_s=record["issued_weight_bytes"] / us / 1000,
        useful_TFLOPS=record["useful_flops"] / us / 1e6,
        useful_MFU=record["useful_flops"] / us / 1e6 / report["peak_fp16_TFLOPS"],
    )


def compare_records(records):
    summary = []
    for key in sorted(
        {(r["k"], r["n"], r["rows"], r["active"], r["format"]) for r in records}
    ):
        dimensions = dict(zip(("k", "n", "rows", "active", "format"), key))
        point = dict(dimensions)
        for backend in ("native", "ascendflow"):
            group = [
                r
                for r in records
                if all(r[k] == v for k, v in dimensions.items())
                and r["backend"] == backend
            ]
            if all("sample" in r for r in group):
                orders = [sum(r["sample"] % 2 == p for r in group) for p in (0, 1)]
                if not orders[0] or orders[0] != orders[1]:
                    raise ValueError(
                        "comparison requires equal samples in both launch orders"
                    )
            point[backend] = {
                metric: statistics.median(r[metric] for r in group)
                for metric in (
                    "task_us",
                    "unique_weight_GB_s",
                    "issued_weight_GB_s",
                    "useful_MFU",
                )
            }
        point["speedup"] = point["ascendflow"]["task_us"] / point["native"]["task_us"]
        summary.append(point)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int)
    parser.add_argument(
        "--shapes", type=lambda s: tuple(map(int, s.lower().split("x"))), nargs="+"
    )
    parser.add_argument(
        "--block-m", type=int, default=0, choices=(0, 16, 128, 256)
    )
    parser.add_argument(
        "--cases",
        type=lambda s: tuple(map(int, s.split(":"))),
        nargs="+",
        default=[(6, 1), (36, 6), (36, 36), (96, 6)],
    )
    parser.add_argument("--experts", type=int, default=384)
    parser.add_argument(
        "--placement", choices=("prefix", "spread", "tail"), default="prefix"
    )
    parser.add_argument("--row-bound", choices=("counts", "capacity"), default="counts")
    parser.add_argument(
        "--graph",
        action="store_true",
        help="time complete bound Graph replay with NPU events",
    )
    parser.add_argument("--graph-nodes", type=int, default=8)
    parser.add_argument(
        "--mean",
        choices=("active", "global"),
        default="active",
        help="caller-known mean: benchmark active experts or production global expert count",
    )
    parser.add_argument(
        "--distribution", choices=("balanced", "hot"), default="balanced"
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=6,
        help="positive even count; equal samples in both launch orders",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", type=Path)
    args = parser.parse_args()
    if args.profile:
        summarize(args)
    else:
        workload(args)


if __name__ == "__main__":
    main()
