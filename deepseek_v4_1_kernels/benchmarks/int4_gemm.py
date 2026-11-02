"""Matched INT4/MXFP4 GEMM workload for msprof op BasicInfo or Default.

Both decoders consume identical P/S bytes at identical addresses, using the
same tiling. Each has its own independent numerical oracle: this measures
the cost of decoding the formats, not the quality of requantizing a model.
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


def matched_weights(n, k, panel_k, block_n):
    """Equal persistent bytes for both formats, with separate decoded oracles."""
    from deepseek_v4_1_kernels.builders.mxfp4_grouped import pack_experts
    from deepseek_v4_1_kernels.ops.int4 import pack_int4_group32
    from deepseek_v4_1_kernels.tests.references.int4 import weight as int4_weight
    from deepseek_v4_1_kernels.tests.references.mxfp4_grouped import fixture, weight

    codes, exponents = fixture(1, n, k)
    ph, sh = pack_experts(
        zip(codes, exponents), k=k, n=n, count=1, panel_k=panel_k, block_n=block_n
    )
    low, high = codes[0] & 15, codes[0] >> 4
    low = np.where(low & 8, -(low & 7).astype(np.int16), low & 7)
    high = np.where(high & 8, -(high & 7).astype(np.int16), high & 7)
    ic = ((low & 15) | ((high & 15) << 4)).astype(np.uint8)
    sc = np.exp2(exponents[0].astype(np.int32) - 128).astype(np.float16)
    ip, isp = pack_int4_group32(ic, sc, panel_k=panel_k, block_n=block_n)
    np.testing.assert_array_equal(ip, ph[0])
    np.testing.assert_array_equal(isp, sh[0])
    return (
        ip,
        isp,
        dict(int4=int4_weight(ic, sc), mxfp4=weight(codes[0], exponents[0], k)),
    )


def run(args):
    if (
        os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != str(args.physical)
        or os.environ.get("ASCEND_DEVICE_ID") != "0"
    ):
        raise ValueError("map exactly one physical NPU to logical zero")
    if args.samples <= 0 or any(m <= 0 for m in args.rows):
        raise ValueError("positive samples and rows required")
    args.output.mkdir(parents=True, exist_ok=False)
    from ascendflow.device import health_snapshot

    health = health_snapshot(args.physical, args.output)
    import torch
    import torch_npu  # noqa: F401
    from ascendflow import TorchRuntime
    from deepseek_v4_1_kernels.benchmarks.op_replay import kernel_replay_boundaries
    from deepseek_v4_1_kernels.ops.int4 import Int4Gemm
    from deepseek_v4_1_kernels.ops.mxfp4_grouped_gemm import native_policy

    torch.set_num_threads(4)
    torch.npu.set_device(0)
    rng, records = np.random.default_rng(831), []
    eviction = torch.empty(
        args.eviction_mb * 1024**2, dtype=torch.uint8, device="npu:0"
    )
    report = dict(
        status="running",
        physical=args.physical,
        health=health,
        method="prebound eager launches, msprof op device tasks; alternate format order by sample",
        cache=f"{args.eviction_mb} MiB zeroed and synchronized before each application launch; profiler replay may affect cache residency",
        included="packed weight load, FP16 dequantization, workspace publication/import, FP32 Cube accumulation, FP16 output",
        excluded="packing, JIT, host submission, eviction, transfers, routing, activation, communication",
        math="same P/S payload and addresses, different decoded weights; separate independent FP64 oracles; no model quality claim",
        bandwidth="unique packed parameter bytes / task duration is effective payload throughput, not measured HBM bandwidth",
        records=records,
    )
    with TorchRuntime() as runtime, kernel_replay_boundaries(runtime):
        operators = {}
        for m in args.rows:
            bm = args.block_m or (16 if m < 128 else 128)
            policy = native_policy(args.k, args.n, block_m=bm)
            vk = policy["STEP_K"] // 2 if policy["BN"] <= 128 else policy["STEP_K"]
            micro = next(v for v in (64, 32, 16) if vk % v == 0)
            for fmt in ("int4", "mxfp4"):
                if (bm, fmt) not in operators:
                    operators[bm, fmt] = Int4Gemm(
                        runtime,
                        k=args.k,
                        n=args.n,
                        block_m=bm,
                        weight_format=fmt,
                        decode_slots=1 if bm < 128 else None,
                        micro_k=micro if bm < 128 else None,
                    )
            params = operators[bm, "int4"].params
            assert params == operators[bm, "mxfp4"].params
            pk, bn = params["PANEL_K"], min(params["BN"], 128)
            ip, isp, reference = matched_weights(args.n, args.k, pk, bn)
            p, s = torch.from_numpy(ip).npu(), torch.from_numpy(isp).npu()
            source = (rng.standard_normal((m, args.k)) * 0.125).astype(np.float16)
            x = torch.from_numpy(source).npu()
            out = torch.empty((m, args.n), dtype=torch.float16, device="npu:0")
            selected = np.unique(np.linspace(0, m - 1, min(m, 3), dtype=int))
            expected, bound = {}, {}
            for fmt, w in reference.items():
                expected[fmt] = (
                    source[selected].astype(np.float64) @ w.astype(np.float64).T
                ).astype(np.float16)
                bound[fmt] = operators[bm, fmt].bind(x, p, s, out=out)
            torch.npu.synchronize()
            for sample in range(args.samples):
                for fmt in ("int4", "mxfp4") if sample % 2 == 0 else ("mxfp4", "int4"):
                    eviction.zero_()
                    torch.npu.synchronize()
                    bound[fmt]()
                    torch.npu.synchronize()
                    actual = out.cpu().numpy()[selected]
                    assert np.isfinite(actual).all()
                    np.testing.assert_allclose(
                        actual, expected[fmt], rtol=0.002, atol=0.002
                    )
                    op = operators[bm, fmt]
                    library = op.kernel.artifact_path
                    record = dict(
                        format=fmt,
                        m=m,
                        k=args.k,
                        n=args.n,
                        sample=sample,
                        kernel=op.kernel.name,
                        params=params,
                        payload_bytes=ip.nbytes + isp.nbytes,
                        reference_passed=True,
                        reference_rows=selected.tolist(),
                        library=str(library),
                        library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
                    )
                    records.append(record)
                    print(json.dumps(record), flush=True)
                    (args.output / "workload.json").write_text(
                        json.dumps(report, indent=2) + "\n"
                    )
    report["status"] = "passed"
    (args.output / "workload.json").write_text(json.dumps(report, indent=2) + "\n")


def summarize(args):
    from deepseek_v4_1_kernels.benchmarks.w8a8_pmu import summarize as pmu_summary

    report = json.loads((args.output / "workload.json").read_text())
    if report["status"] != "passed":
        raise ValueError("profiling requires a completed numerical check")
    samples = defaultdict(list)
    for file in args.profile.rglob("OpBasicInfo*.csv"):
        (row,) = csv.DictReader(file.open())
        samples[row["Op Name"]].append((int(file.parent.name), file, row))
    for rows in samples.values():
        rows.sort(key=lambda entry: entry[0])
    offsets, groups = defaultdict(int), defaultdict(list)
    for record in report["records"]:
        name = record["kernel"]
        _, file, row = samples[name][offsets[name]]
        offsets[name] += 1
        us = float(row["Task Duration(us)"])
        record.update(
            task_us=us,
            basic_csv=str(file.resolve()),
            effective_payload_GB_s=record["payload_bytes"] / us / 1000,
            useful_TFLOPS=2 * record["m"] * record["n"] * record["k"] / us / 1e6,
        )
        groups[record["m"], record["format"]].append(record)
    if sum(map(len, samples.values())) != len(report["records"]):
        raise ValueError("unmatched profiler samples")
    summary = []
    for m in sorted({r["m"] for r in report["records"]}):
        row = dict(m=m, k=report["records"][0]["k"], n=report["records"][0]["n"])
        for fmt in ("int4", "mxfp4"):
            values = groups[m, fmt]
            median = statistics.median(r["task_us"] for r in values)
            row[fmt] = dict(
                median_us=median,
                min_us=min(r["task_us"] for r in values),
                max_us=max(r["task_us"] for r in values),
                samples=len(values),
                effective_payload_GB_s=values[0]["payload_bytes"] / median / 1000,
                useful_TFLOPS=2 * m * row["n"] * row["k"] / median / 1e6,
                params=values[0]["params"],
            )
        row["speedup"] = row["mxfp4"]["median_us"] / row["int4"]["median_us"]
        summary.append(row)
    report["summary"] = summary
    report["pmu"] = pmu_summary(args.profile)
    (args.output / "profile.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int)
    parser.add_argument("--k", type=int, default=5120)
    parser.add_argument("--n", type=int, default=4608)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 6, 32, 128, 512])
    parser.add_argument("--block-m", type=int)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--eviction-mb", type=int, default=512)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", type=Path, help="parse existing msprof output")
    args = parser.parse_args()
    summarize(args) if args.profile else run(args)


if __name__ == "__main__":
    main()
