"""One cold msprof op capture per batch/active-expert point, with a baseline.

Select mxfp4* with BasicInfo and warm-up=0. Times two fused GEMMs and
SwiGLU, excluding task preparation, routing and HCCL. Graph replay is qualified
by the independent operator and layer tests.
Parameter traffic counts each locally active expert once, including FP16 scales.
The baseline directory contains read-only source snapshots, never a serving backend.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
from deepseek_v4_1_kernels.benchmarks.op_replay import kernel_replay_boundaries


def counts_for(batch, active, *, experts=384, ep=1, rank=0):
    if not 6 <= active <= min(experts, batch * 6):
        raise ValueError("active experts must lie between top-k and routed slots")
    # Consecutive groups of six contain distinct experts. Spread the active
    # labels across EP shards before selecting a rank, without renormalizing.
    ordinal = np.arange(batch * 6) % active
    ids = (ordinal % ep) * (experts // ep) + ordinal // ep
    counts = np.bincount(ids, minlength=experts)
    assert np.count_nonzero(counts) == active and counts.max() <= batch
    width = experts // ep
    return counts[rank * width : (rank + 1) * width]


def points(batches, active_values):
    for batch in batches:
        possible = min(384, batch * 6)
        for active in sorted({6, possible, *active_values}):
            if 6 <= active <= possible:
                yield batch, active


def load_snapshot(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def write_results(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(path)
    records = []
    for point in report["points"]:
        for name, result in point["results"].items():
            records.append(
                {k: v for k, v in point.items() if k != "results"}
                | {"implementation": name}
                | result
            )
    if records:
        with path.with_suffix(".csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)


def parse_profile(directory, output):
    report = json.loads((output / "result.json").read_text())
    if report.get("status") not in ("passed", "partial") or not all(
        result.get("reference_passed")
        for point in report["points"]
        for result in point["results"].values()
    ):
        raise ValueError("performance requires a completed numerical check")
    samples = {}
    for path in directory.rglob("duration.bin"):
        sample = path.parent.parent
        key = sample.parent.name, int(sample.name)
        if key in samples:
            raise ValueError(f"duplicate profiler sample: {key}")
        samples[key] = sample
    counters = {}
    raw_samples = 0
    for point in report["points"]:
        for result in point["results"].values():
            durations = []
            files = []
            for name in result["kernels"]:
                index = counters.get(name, 0)
                sample = samples[name, index]
                tables = list(sample.glob("OpBasicInfo*.csv"))
                if len(tables) == 1:
                    (row,) = list(csv.DictReader(tables[0].open()))
                    if row["Op Name"] != name:
                        raise ValueError(f"profile operator differs: {row}")
                    durations.append(float(row["Task Duration(us)"]))
                    files.append(str(tables[0]))
                else:
                    # msprof op 26.1 exports CSV only for indices 0..999 per
                    # kernel. All launches retain their hardware task records.
                    # 910B3's system counter runs at 50 MHz, independently of
                    # the Cube clock. Mixed tasks contain both AIC/AIV records.
                    dump = sample / "dump"
                    info = (dump / "op_basic_info.txt").read_text()
                    if "Run Soc Version=Ascend910B3\n" not in info or tables:
                        raise ValueError(f"unsupported profiler sample: {sample}")
                    path = dump / "duration.bin"
                    data = path.read_bytes()
                    if len(data) not in (128, 256):
                        raise ValueError(f"unexpected task record size: {path}")
                    times = [
                        struct.unpack_from("<Q", data, offset + 8)[0]
                        for offset in range(0, len(data), 64)
                    ]
                    durations.append((max(times) - min(times)) / 50)
                    files.append(str(path))
                    raw_samples += 1
                counters[name] = index + 1
            us = sum(durations)
            gbs = result["unique_expert_bytes"] / us / 1000
            tflops = result["useful_flops"] / us / 1e6
            result.update(
                us=us,
                GB_s=gbs,
                MBU=gbs / 1600,
                useful_TFLOPS=tflops,
                MFU=tflops / 294.912,
                kernel_us=durations,
                profile_samples=files,
            )
        if "baseline" in point["results"]:
            point["speedup"] = (
                point["results"]["baseline"]["us"] / point["results"]["current"]["us"]
            )
    if sum(counters.values()) != len(samples):
        raise ValueError("unmatched profiler samples; verify capture filtering")
    report["profile_status"] = "parsed"
    report["raw_task_samples"] = raw_samples
    write_results(output / "result.json", report)


def run(args):
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != str(args.physical):
        raise ValueError("bind the selected physical NPU before importing Torch")
    if os.environ.get("ASCEND_DEVICE_ID") != "0":
        raise ValueError("ASCEND_DEVICE_ID must be logical device zero")
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    import torch_npu  # noqa: F401
    from ascendflow import TorchRuntime
    from deepseek_v4_1_kernels.builders.mxfp4_grouped import pack_experts
    from deepseek_v4_1_kernels.ops.elementwise import PackedClippedSwiGLU
    from deepseek_v4_1_kernels.ops.mxfp4_grouped_gemm import (
        MXFP4GroupedGemm,
        native_policy,
    )
    from deepseek_v4_1_kernels.tests.references.mxfp4_grouped import fixture, weight

    torch.set_num_threads(4)
    torch.npu.set_device(0)
    torch.manual_seed(41)
    baseline = (
        load_snapshot(
            args.baseline / "ascendflow_ops_mxfp4.py", "decode_baseline_kernel"
        )
        if args.baseline
        else None
    )
    baseline_policy = (
        load_snapshot(
            args.baseline / "ops_mxfp4_grouped_gemm.py", "decode_baseline_ops"
        ).native_policy
        if args.baseline
        else None
    )
    e, h, j = 384 // args.ep, 5120, 2304 // args.tp
    report = {
        "physical": args.physical,
        "tp": args.tp,
        "ep": args.ep,
        "ep_rank": args.ep_rank,
        "baseline_revision": (args.baseline / "revision.txt").read_text().strip()
        if args.baseline
        else None,
        "timing": "one cold eager kernel launch per implementation per point under msprof op BasicInfo, warm-up=0; no repeated timing or steady load",
        "included": "two self-written fused compressed-weight GEMMs and SwiGLU",
        "excluded": "device tile plans, router, gather/combine, shared experts, HCCL, packing, compilation, eviction",
        "weights": "synthetic identical E2M1 values at distinct expert addresses; scale groups vary; not checkpoint route statistics",
        "routes": "exact active-expert count, balanced counts, six distinct experts per token, balanced EP ownership",
        "payload": "locally active expert FP4 parameters plus FP16 group32 scales, counted once per point",
        "hbm_GB_s": 1600.0,
        "fp16_TFLOPS": 294.912,
        "points": [],
    }
    eviction = torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device="npu:0")
    with TorchRuntime() as runtime, kernel_replay_boundaries(runtime):
        kernels, payloads, weights, reference_weights = {}, {}, {}, {}
        for projection, k, n, seed in (("up", h, 2 * j, 71), ("down", j, h, 89)):
            codes, scales = fixture(1, n, k, seed=seed)
            reference_weights[projection] = torch.from_numpy(
                weight(codes[0], scales[0], k)
            ).double()
            for implementation in ("current", "baseline") if baseline else ("current",):
                policy_fn = (
                    native_policy if implementation == "current" else baseline_policy
                )
                params = policy_fn(k, n)
                packed, exponents = pack_experts(
                    zip(codes, scales),
                    k=k,
                    n=n,
                    count=1,
                    panel_k=params["PANEL_K"],
                    block_n=min(params["BN"], 128),
                )
                pair = [
                    torch.from_numpy(value).npu().expand(e, -1).contiguous()
                    for value in (packed, exponents)
                ]
                weights[implementation, projection] = pair
                payloads[implementation, projection] = sum(
                    t.numel() * t.element_size() // e for t in pair
                )
                if implementation == "current":
                    kernels[implementation, projection] = MXFP4GroupedGemm(
                        runtime,
                        logical_k=k,
                        logical_n=n,
                        experts=e,
                        metadata=True,
                    )
                else:
                    for policy in ("small",):
                        kernels[implementation, projection, policy] = (
                            baseline.mxfp4_grouped_gemm_metadata.compile(
                                runtime=runtime,
                                E=e,
                                SEARCH_STEPS=e.bit_length(),
                                **policy_fn(k, n, policy=policy),
                            )
                        )
        act = PackedClippedSwiGLU(runtime, dimension=j, dtype="f16", prefix=True)
        stream = torch.npu.Stream()
        report["profile_boundary"] = "producer_stream_complete_before_snapshot"
        for number, (batch, active) in enumerate(points(args.batches, args.active)):
            counts = counts_for(batch, active, ep=args.ep, rank=args.ep_rank)
            local_active, rows = int(np.count_nonzero(counts)), int(counts.sum())
            if not rows:
                continue
            # Serving cannot read the active histogram back before replay: use
            # the batch bound, rather than specializing to this point's counts.
            capacity = batch * 6
            with torch.npu.stream(stream):
                x = (
                    torch.randn((capacity, h), device="npu:0", dtype=torch.float16)
                    * 0.125
                )
                gu = torch.empty((capacity, 2 * j), device="npu:0", dtype=torch.float16)
                activated = torch.empty(
                    (capacity, j), device="npu:0", dtype=torch.float16
                )
                out = torch.empty((capacity, h), device="npu:0", dtype=torch.float16)
                entries, begin = [local_active, rows, 0, 1], 0
                for expert, count in enumerate(counts):
                    if count:
                        entries += [expert, begin, int(count), 0]
                    begin += int(count)
                entries += [-1] * (4 * (e + 1) - len(entries))
                metadata = torch.tensor(entries, device="npu:0", dtype=torch.int64)
                activate = act.bind(gu, out=activated, rows=metadata[1:2])
                bound = {}
                for name in ("current", "baseline") if baseline else ("current",):
                    calls = []
                    for projection, a, c in (("up", x, gu), ("down", activated, out)):
                        p, s = weights[name, projection]
                        if name == "current":
                            call = kernels[name, projection].bind(
                                a,
                                p,
                                s,
                                metadata,
                                out=c,
                                max_expert_rows=batch,
                                mean_expert_rows=capacity / 384,
                            )
                        else:
                            policy = "large" if capacity >= e * 128 else "small"
                            if (name, projection, policy) not in kernels:
                                kernels[name, projection, policy] = (
                                    baseline.mxfp4_grouped_gemm_metadata.compile(
                                        runtime=runtime,
                                        E=e,
                                        SEARCH_STEPS=e.bit_length(),
                                        **baseline_policy(
                                            a.shape[1], c.shape[1], policy=policy
                                        ),
                                    )
                                )
                            call = kernels[name, projection, policy].bind(
                                A=a, P=p, S2=s, Metadata=metadata, C=c
                            )
                        calls.append(call)
                    bound[name] = (calls[0], activate, calls[1])
                result = {
                    "batch": batch,
                    "global_active_experts": active,
                    "local_active_experts": local_active,
                    "local_routed_rows": rows,
                    "max_rows_per_expert": int(counts.max()),
                    "estimated_mean_expert_rows": capacity / 384,
                    "results": {},
                }
                sample = torch.tensor(
                    np.unique(np.linspace(0, rows - 1, min(rows, 3), dtype=int)),
                    device="npu:0",
                )
                reference_up = (
                    (x[sample].cpu().double() @ reference_weights["up"].t())
                    .half()
                    .float()
                )
                g, u = reference_up.chunk(2, dim=1)
                g, u = g.clamp(max=10), u.clamp(-10, 10)
                reference_activation = (g * torch.sigmoid(g) * u).half()
                expected = (
                    (reference_activation.double() @ reference_weights["down"].t())
                    .half()
                    .float()
                )
                names = list(bound)
                if number % 2:
                    names.reverse()
                for name in names:
                    calls = bound[name]
                    kernel_names = []
                    for call in calls:
                        kernel_names.extend(
                            getattr(
                                call,
                                "kernel_names",
                                ("clipped_swiglu_packed_prefix",)
                                if call is activate
                                else ("mxfp4_grouped_gemm_metadata",),
                            )
                        )
                    # One cold application invocation. msprof's per-kernel
                    # device clock excludes host waits and replay memory traffic.
                    eviction.zero_()
                    stream.synchronize()
                    for call in calls:
                        call()
                    stream.synchronize()
                    actual = out[sample].cpu().float()
                    relative = float(
                        (actual - expected).norm() / expected.norm().clamp_min(1e-20)
                    )
                    if not actual.isfinite().all() or relative > 0.003:
                        torch.save(
                            {
                                "actual": actual,
                                "expected": expected,
                                "x": x[sample].cpu(),
                                "counts": counts,
                            },
                            args.output / "failure.pt",
                        )
                        raise AssertionError(
                            f"independent reference differs: {name=}, {batch=}, {active=}, {relative=}"
                        )
                    payload = local_active * sum(
                        payloads[name, p] for p in ("up", "down")
                    )
                    result["results"][name] = {
                        "kernels": kernel_names,
                        "block_m": [
                            getattr(call, "block_m", None)
                            for call in (calls[0], calls[2])
                        ],
                        "unique_expert_bytes": payload,
                        "useful_flops": 6 * rows * h * j,
                        "reference_relative_rms": relative,
                        "reference_rows": sample.cpu().tolist(),
                        "reference_passed": bool(actual.isfinite().all())
                        and relative <= 0.003,
                    }
                report["points"].append(result)
                write_results(args.output / "result.json", report)
                print(json.dumps(result), flush=True)
                del bound, expected, x, gu, activated, out, metadata
                stream.synchronize()
    report["status"] = "passed"
    write_results(args.output / "result.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int)
    parser.add_argument("--parse-profile", type=Path)
    parser.add_argument("--tp", type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument("--ep", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--ep-rank", type=int, default=0)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--batches",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 6, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192],
    )
    parser.add_argument(
        "--active",
        type=int,
        nargs="+",
        default=[
            6,
            8,
            12,
            16,
            19,
            20,
            21,
            24,
            31,
            32,
            33,
            40,
            48,
            64,
            96,
            128,
            192,
            256,
            320,
            384,
        ],
    )
    args = parser.parse_args()
    if args.parse_profile:
        parse_profile(args.parse_profile, args.output)
        return
    if args.physical is None:
        parser.error("--physical is required for device execution")
    if args.tp * args.ep != 8 or not 0 <= args.ep_rank < args.ep:
        parser.error("require TP*EP=8 and a valid EP rank")
    if min(args.batches) <= 0 or any(not 6 <= v <= 384 for v in args.active):
        parser.error("positive batches and active counts in [6,384] required")
    run(args)


if __name__ == "__main__":
    main()
