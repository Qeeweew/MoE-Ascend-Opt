"""Matched INT4/MXFP4 GMM: msprof device tasks and compressed-weight GB/s.

Top-6 routes have exactly the requested number of active experts. Each expert
owns distinct packed device addresses; synthetic values are identical to keep
the FP64 numerical oracle bounded. Routing preparation is outside GEMM tasks.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np


def route_counts(batch, active, experts):
    if not 6 <= active <= min(experts, batch * 6):
        raise ValueError("active experts must be between top-k=6 and route count")
    return np.bincount(np.arange(batch * 6) % active, minlength=experts)


def weight_traffic(counts, k, n, bm):
    """Exact packed-code/scale bytes issued by complete K/N tiles, no padding."""
    code_per_expert, scale_per_expert = k * n // 2, k * n // 32 * 2
    active = int(np.count_nonzero(counts))
    visits = sum((int(c) + bm - 1) // bm for c in counts)
    return dict(
        unique_code_bytes=active * code_per_expert,
        unique_scale_bytes=active * scale_per_expert,
        unique_weight_bytes=active * (code_per_expert + scale_per_expert),
        issued_code_bytes=visits * code_per_expert,
        issued_scale_bytes=visits * scale_per_expert,
        issued_weight_bytes=visits * (code_per_expert + scale_per_expert),
        expert_tile_visits=visits,
    )


def library_identity(kernel):
    """Include actual JIT constexpr values, not a reconstructed tiling policy."""
    library = kernel.artifact_path
    ready = json.loads((library.parents[2] / "ready.json").read_text())
    return dict(
        library=str(library),
        sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
        constants=dict(ready["identity"]["constants"]),
        metadata=kernel.metadata,
    )


def verify_pmu_weight_reads(report):
    """AIV GM->UB is exactly codes+scales; compare it with the tile schedule.

    This is a GM payload counter. Preserve weighted L2 hit/miss counts so a
    repeated hot-cache load cannot be called a physical HBM load.
    """
    samples = {sample["directory"]: sample for sample in report["pmu"]}
    for record in report["records"]:
        sample = samples[str(Path(record["basic_csv"]).parent)]
        memory = next(
            (v for k, v in sample["tables"].items() if k.startswith("Memory_")), None
        )
        if memory is None:
            continue
        aiv = memory["actors"]["aiv"]
        read_bytes = round(aiv["GM_to_UB_datas(KB)"]["sum"] * 1024)
        if read_bytes != record["issued_weight_bytes"]:
            raise ValueError(
                f"weight-read count differs: {read_bytes} vs {record['issued_weight_bytes']}"
            )
        l2 = next(v for k, v in sample["tables"].items() if k.startswith("L2Cache_"))[
            "actors"
        ]["aiv"]
        hit = sum(
            l2[f"aiv_r{i}_read_cache_hit"]["mean"]
            * l2[f"aiv_r{i}_read_cache_hit"]["count"]
            for i in (0, 1)
        )
        miss = sum(
            l2[f"aiv_r{i}_read_cache_miss_allocate"]["mean"]
            * l2[f"aiv_r{i}_read_cache_miss_allocate"]["count"]
            for i in (0, 1)
        )
        record.update(
            pmu_weight_read_verified=True,
            pmu_weight_gm_bytes=read_bytes,
            pmu_weight_gm_GB_s=read_bytes / record["task_us"] / 1000,
            aiv_L2_read_hit_pct=100 * hit / (hit + miss),
        )


def workload(args):
    if (
        os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != str(args.physical)
        or os.environ.get("ASCEND_DEVICE_ID") != "0"
    ):
        raise ValueError("map the physical NPU explicitly to logical zero")
    if (
        args.samples <= 0
        or args.experts < 6
        or args.eviction_mb <= 0
        or any(batch <= 0 for batch in args.batches)
    ):
        raise ValueError("positive samples/eviction and at least six experts required")
    if args.only_active and not args.active:
        raise ValueError("--only-active requires at least one --active value")
    args.output.mkdir(parents=True, exist_ok=False)
    from ascendflow.device import health_snapshot

    health = health_snapshot(args.physical, args.output)
    import torch
    import torch_npu  # noqa: F401
    from ascendflow import TorchRuntime
    from deepseek_v4_1_kernels.benchmarks.int4_gemm import matched_weights
    from deepseek_v4_1_kernels.benchmarks.op_replay import kernel_replay_boundaries
    from deepseek_v4_1_kernels.ops import Int4GroupedGemm, MXFP4GroupedGemm

    torch.set_num_threads(4)
    torch.npu.set_device(0)
    rng, records, identities = np.random.default_rng(911), [], {}
    report = dict(
        status="running",
        physical=args.physical,
        health=health,
        k=args.k,
        n=args.n,
        experts=args.experts,
        top_k=6,
        policy="host mean rows = batch*6/experts, not actual hot-expert counts",
        timing="msprof op device task, prebound eager GEMM; alternating format order",
        cache=f"{args.eviction_mb} MiB eviction before every launch; profiler replay can affect cache",
        math="same P/S bytes and addresses; separately decoded FP16 weights checked with FP64 GEMM",
        weights="identical synthetic values at distinct expert device addresses; not checkpoint quantization quality",
        included="compressed weight/scale loads, dequantization, workspace, Cube, output",
        excluded="packing, JIT, eviction, plan construction, routing, SwiGLU, communication, transfers",
        bandwidth="decimal GB/s = compressed code+FP16 scale bytes / task_us / 1000; unique and issued (M-tile rereads) separate; not HBM PMU",
        identities=identities,
        records=records,
    )
    eviction = torch.empty(
        args.eviction_mb * 1024**2, device="npu:0", dtype=torch.uint8
    )
    with TorchRuntime() as runtime, kernel_replay_boundaries(runtime):
        operators = {
            fmt: cls(
                runtime,
                logical_k=args.k,
                logical_n=args.n,
                experts=args.experts,
                metadata=True,
            )
            for fmt, cls in (("int4", Int4GroupedGemm), ("mxfp4", MXFP4GroupedGemm))
        }
        params = operators["int4"].params
        assert params == operators["mxfp4"].params
        ph, sh, reference = matched_weights(
            args.n, args.k, params["PANEL_K"], min(params["BN"], 128)
        )
        p, s = [
            torch.from_numpy(v).npu().expand(args.experts, -1).contiguous()
            for v in (ph, sh)
        ]
        assert (
            p.numel() * p.element_size() + s.numel() * s.element_size()
            == args.experts * args.k * args.n * 9 // 16
        )
        for batch in args.batches:
            active_values = (
                sorted({6, min(args.experts, batch * 6), *args.active})
                if not args.only_active
                else args.active
            )
            for active in active_values:
                if not 6 <= active <= min(args.experts, batch * 6):
                    continue
                counts = route_counts(batch, active, args.experts)
                rows, begin = batch * 6, 0
                entries = [active, rows, 0, 1]
                for expert, count in enumerate(counts):
                    if count:
                        entries += [expert, begin, int(count), 0]
                    begin += int(count)
                entries += [-1] * (4 * (args.experts + 1) - len(entries))
                metadata = torch.tensor(entries, device="npu:0", dtype=torch.int64)
                source = (rng.standard_normal((rows, args.k)) * 0.125).astype(
                    np.float16
                )
                x = torch.from_numpy(source).npu()
                out = torch.empty((rows, args.n), device="npu:0", dtype=torch.float16)
                selected = np.unique(np.linspace(0, rows - 1, min(rows, 7), dtype=int))
                expected = {
                    fmt: (
                        source[selected].astype(np.float64) @ w.astype(np.float64).T
                    ).astype(np.float16)
                    for fmt, w in reference.items()
                }
                bound = {
                    fmt: op.bind(
                        x,
                        p,
                        s,
                        metadata,
                        out=out,
                        max_expert_rows=batch,
                        mean_expert_rows=rows / args.experts,
                    )
                    for fmt, op in operators.items()
                }
                assert bound["int4"].block_m == bound["mxfp4"].block_m
                bm = bound["int4"].block_m
                for fmt, op in operators.items():
                    kernel = op.variants[bm]
                    identity = library_identity(kernel)
                    identities[f"{fmt}:BM{bm}"] = identity
                torch.npu.synchronize()
                for sample in range(args.samples):
                    for fmt in (
                        ("int4", "mxfp4") if sample % 2 == 0 else ("mxfp4", "int4")
                    ):
                        eviction.zero_()
                        torch.npu.synchronize()
                        bound[fmt]()
                        torch.npu.synchronize()
                        actual = out.cpu().numpy()[selected]
                        assert np.isfinite(actual).all()
                        np.testing.assert_allclose(
                            actual, expected[fmt], rtol=0.002, atol=0.002
                        )
                        record = dict(
                            batch=batch,
                            routed_rows=rows,
                            active_experts=active,
                            mean_rows_per_active=rows / active,
                            max_rows_per_expert=int(counts.max()),
                            estimated_mean_expert_rows=rows / args.experts,
                            format=fmt,
                            sample=sample,
                            block_m=bm,
                            kernel=operators[fmt].variants[bm].name,
                            reference_passed=True,
                            reference_rows=selected.tolist(),
                            **weight_traffic(counts, args.k, args.n, bm),
                        )
                        records.append(record)
                        print(json.dumps(record), flush=True)
                        (args.output / "workload.json").write_text(
                            json.dumps(report, indent=2) + "\n"
                        )
    if not records:
        raise ValueError("no valid batch/active-expert points selected")
    report["status"] = "passed"
    (args.output / "workload.json").write_text(json.dumps(report, indent=2) + "\n")


def summarize(args):
    from deepseek_v4_1_kernels.benchmarks.w8a8_pmu import summarize as pmu_summary

    report = json.loads((args.output / "workload.json").read_text())
    if report["status"] != "passed" or not all(
        r["reference_passed"] for r in report["records"]
    ):
        raise ValueError("completed numerical checks required")
    for identity in report["identities"].values():
        library = Path(identity["library"])
        if hashlib.sha256(library.read_bytes()).hexdigest() != identity["sha256"]:
            raise ValueError("profiled kernel library changed")
        ready = json.loads((library.parents[2] / "ready.json").read_text())
        identity["constants"] = dict(ready["identity"]["constants"])
    samples = defaultdict(list)
    for file in args.profile.rglob("OpBasicInfo*.csv"):
        (row,) = csv.DictReader(file.open())
        samples[row["Op Name"]].append((int(file.parent.name), file, row))
    for values in samples.values():
        values.sort(key=lambda entry: entry[0])
    offsets, groups = defaultdict(int), defaultdict(list)
    for record in report["records"]:
        name = record["kernel"]
        _, path, row = samples[name][offsets[name]]
        offsets[name] += 1
        us = float(row["Task Duration(us)"])
        record.update(
            task_us=us,
            basic_csv=str(path.resolve()),
            unique_weight_GB_s=record["unique_weight_bytes"] / us / 1000,
            issued_weight_GB_s=record["issued_weight_bytes"] / us / 1000,
        )
        groups[record["batch"], record["active_experts"], record["format"]].append(
            record
        )
    if sum(map(len, samples.values())) != len(report["records"]):
        raise ValueError("unmatched profiler samples")
    summary = []
    for batch, active in sorted(
        {(r["batch"], r["active_experts"]) for r in report["records"]}
    ):
        point = dict(batch=batch, active_experts=active)
        for fmt in ("int4", "mxfp4"):
            records = groups[batch, active, fmt]
            first = records[0]
            us = statistics.median(r["task_us"] for r in records)
            point[fmt] = dict(
                median_us=us,
                min_us=min(r["task_us"] for r in records),
                max_us=max(r["task_us"] for r in records),
                samples=len(records),
                block_m=first["block_m"],
                unique_weight_bytes=first["unique_weight_bytes"],
                issued_weight_bytes=first["issued_weight_bytes"],
                unique_weight_GB_s=first["unique_weight_bytes"] / us / 1000,
                issued_weight_GB_s=first["issued_weight_bytes"] / us / 1000,
            )
        point["speedup"] = point["mxfp4"]["median_us"] / point["int4"]["median_us"]
        summary.append(point)
    report["summary"] = summary
    report["pmu"] = pmu_summary(args.profile)
    verify_pmu_weight_reads(report)
    (args.output / "profile.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--k", type=int, default=5120)
    parser.add_argument("--n", type=int, default=4608)
    parser.add_argument("--experts", type=int, default=384)
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 6, 32, 128, 512])
    parser.add_argument("--active", nargs="+", type=int, default=[])
    parser.add_argument("--only-active", action="store_true")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--eviction-mb", type=int, default=512)
    args = parser.parse_args()
    summarize(args) if args.profile else workload(args)


if __name__ == "__main__":
    main()
