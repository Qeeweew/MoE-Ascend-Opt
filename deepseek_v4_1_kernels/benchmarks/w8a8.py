"""Group128/256 W8A8 correctness and Graph/task timing on one explicit physical NPU.

Build each immutable shape with builders.w8a8 before invoking this entry.
Weight quantization, layout conversion and H2D are excluded. Both GEMM-only
and BF16 dynamic-quantization plus GEMM timings are reported.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import torch
import torch_npu
from deepseek_v4_1_kernels.benchmarks.torch_npu_dense_int8 import measure


def run(
    directory,
    *,
    physical,
    output,
    copies=8,
    calls=16,
    samples=11,
    profile=False,
):
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != str(physical):
        raise ValueError(
            "bind exactly the selected physical card before importing Torch"
        )
    health = subprocess.check_output(["npu-smi", "info"], text=True)
    if (
        health.count("OK") < 8
        or f"No running processes found in NPU {physical}" not in health
    ):
        raise RuntimeError("all devices must be healthy and target card idle")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".health.txt").write_text(health)
    from ascendflow import load_kernel
    from deepseek_v4_1_kernels.tests.references.w8a8 import (
        grouped_reference,
        quantize_group,
    )

    torch.set_num_threads(4)
    torch.manual_seed(128)
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    device_name = torch.npu.get_device_name(0)
    # Dense INT8: 20 Cube cores * 1800 MHz * 2 * 16 * 32 * 16.
    peak_int8_tops = 589.824 if device_name in {"Ascend910B3", "910B3"} else None
    directory = Path(directory)
    aq = load_kernel(
        directory / "quantize/quantize_bf16_group.so",
        "quantize_bf16_group",
        device=0,
    )
    mm = load_kernel(directory / "gemm/w8a8_group.so", "w8a8_group", device=0)
    specs = {s["name"]: s for s in mm.metadata["tensors"]}
    m, k = specs["A"]["shape"]
    n = specs["W"]["shape"][0]
    group_size = k // specs["AS"]["shape"][0]
    layout = specs["W"]["layout"]
    identity_path = directory / "identity.json"
    build_identity = (
        json.loads(identity_path.read_text()) if identity_path.exists() else {}
    )
    parameters = build_identity.get("parameters", {})
    scale_multiplier = parameters.get("ACTIVATION_SCALE_MULTIPLIER", 1.0)
    bridge_slots = parameters.get("BRIDGE_SLOTS", 2)
    ac = torch.randn(m, k, dtype=torch.bfloat16)
    wc = torch.randint(-127, 128, (n, k), dtype=torch.int8)
    swc = (torch.rand(k // group_size, n) * 0.001 + 0.0001).half()
    a = ac.npu()
    q = torch.empty((m, k), dtype=torch.int8, device="npu:0")
    sa = torch.empty((k // group_size, m), dtype=torch.float16, device="npu:0")
    sw = swc.npu()
    guard = torch.full((m * n + 32,), -77.0, dtype=torch.bfloat16, device="npu:0")
    c = guard[: m * n].view(m, n)
    weights = []
    for _ in range(copies):
        w = wc.npu()
        if layout == "NZ":
            w = torch_npu.npu_format_cast(w, 29)
        if torch_npu.get_npu_format(w) != (29 if layout == "NZ" else 2):
            if layout == "NZ" or torch_npu.get_npu_format(w) not in {0, 2}:
                raise RuntimeError(
                    "weight storage format differs from compiled contract"
                )
        weights.append(w)
    quant = aq.bind(a, q, sa)
    gemms = [mm.bind(q, w, sa, sw, c) for w in weights]
    quant()
    gemms[0]()
    torch.npu.synchronize()
    rows = torch.linspace(0, m - 1, min(8, m)).long().unique()
    cols = torch.linspace(0, n - 1, 17).long().unique()
    qref, sref = quantize_group(ac[rows], group_size, scale_multiplier=scale_multiplier)
    qactual = q[rows.npu()].cpu()
    sactual = sa[:, rows.npu()].cpu()
    if not torch.equal(qref, qactual) or not torch.equal(sref, sactual):
        raise AssertionError(
            "BF16 input quantization differs from direct RNE CPU reference"
        )
    ref = grouped_reference(
        qref,
        wc[cols],
        sref,
        swc[:, cols],
        fix_partial=True,
        fp16_coefficient=True,
        group_size=group_size,
        activation_scale_multiplier=scale_multiplier,
    )
    exact_scale_ref = grouped_reference(
        qref,
        wc[cols],
        sref,
        swc[:, cols],
        dtype=torch.float64,
        group_size=group_size,
        activation_scale_multiplier=scale_multiplier,
    )
    fix_only_ref = grouped_reference(
        qref,
        wc[cols],
        sref,
        swc[:, cols],
        fix_partial=True,
        dtype=torch.float64,
        group_size=group_size,
        activation_scale_multiplier=scale_multiplier,
    )
    coefficient_ref = grouped_reference(
        qref,
        wc[cols],
        sref,
        swc[:, cols],
        fix_partial=True,
        fp16_coefficient=True,
        dtype=torch.float64,
        group_size=group_size,
        activation_scale_multiplier=scale_multiplier,
    )
    actual = c[rows.npu()][:, cols.npu()].cpu()
    torch.testing.assert_close(actual.float(), ref.float(), rtol=0.008, atol=1e-4)
    if not torch.isfinite(c).all().item() or not torch.equal(
        guard[-32:].cpu(), torch.full((32,), -77.0, dtype=torch.bfloat16)
    ):
        raise AssertionError("nonfinite output or canary overwrite")
    records = []
    graphs = []
    for method in ["gemm", "bf16_quant_plus_gemm", "quantize"]:

        def call(index=0):
            if method != "gemm":
                quant()
            if method != "quantize":
                gemms[index]()
            return c

        timings, graph, _ = measure(call, calls, samples, copies)
        graphs.append(graph)
        median = statistics.median(timings)
        tops = 2 * m * n * k / (median * 1e6) if method != "quantize" else None
        records.append(
            dict(
                method=method,
                median_us=median,
                samples_us=timings,
                tops=tops,
                int8_mfu=tops / peak_int8_tops
                if tops is not None and peak_int8_tops is not None
                else None,
                weight_effective_gbs=(n * k + 2 * n * (k // group_size))
                / (median * 1e3)
                if method != "quantize"
                else None,
            )
        )
    # Replay must consume updates to the same addresses after capture.
    a.neg_()
    graphs[1].replay()
    torch.npu.synchronize()
    torch.testing.assert_close(
        c[rows.npu()][:, cols.npu()].cpu().float(),
        (-ref).float(),
        rtol=0.008,
        atol=1e-4,
    )
    task_records = []
    graph_task_records = []
    profile_graph_timing = None
    if profile:
        profile_dir = output.parent / (output.stem + "-profile")
        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.NPU],
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                str(profile_dir)
            ),
        ) as prof:
            for _ in range(3):
                quant()
                gemms[0]()
                prof.step()
        for file in profile_dir.rglob("kernel_details.csv"):
            with file.open() as stream:
                task_records.extend(dict(row) for row in csv.DictReader(stream))
        graph_profile_dir = output.parent / (output.stem + "-graph-profile")
        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.NPU],
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                str(graph_profile_dir)
            ),
        ) as prof:
            start, stop = (torch.npu.Event(enable_timing=True) for _ in range(2))
            wall_start = time.perf_counter_ns()
            start.record()
            graphs[0].replay()
            stop.record()
            stop.synchronize()
            profile_graph_timing = dict(
                event_per_call_us=start.elapsed_time(stop) * 1000 / calls,
                host_wall_per_call_us=(time.perf_counter_ns() - wall_start)
                / 1000
                / calls,
            )
            prof.step()
        for file in graph_profile_dir.rglob("kernel_details.csv"):
            with file.open() as stream:
                graph_task_records.extend(dict(row) for row in csv.DictReader(stream))
    report = dict(
        physical=physical,
        logical=0,
        device_name=device_name,
        peak_int8_tops=peak_int8_tops,
        mfu_denominator="dense INT8 rated peak; not FP16 peak or PMU pipe ratio",
        m=m,
        n=n,
        k=k,
        weight_layout=layout,
        scale_dtype="float16",
        group_size=group_size,
        activation_scale_multiplier=scale_multiplier,
        bridge_slots=bridge_slots,
        implementation=build_identity.get("implementation", "legacy"),
        build_identity=build_identity,
        weight_copies=copies,
        calls=calls,
        samples=samples,
        timing="NPU Graph event stream span per call; isolated tasks separately in device_tasks",
        activation_quantization="FP32 statistics, stored FP16 scale, direct FP32 RNE INT8",
        reference=f"independent CPU INT64 K{group_size} dot, FP16 FIX partial and coefficient, FP64 reduction, BF16 output",
        quantization_exact=True,
        updated_graph=True,
        canary=True,
        sampled_relative_l2=float(
            (actual.float() - ref.float()).norm() / ref.float().norm()
        ),
        numerical_error=dict(
            fix_partial_relative_l2=float(
                (fix_only_ref - exact_scale_ref).norm() / exact_scale_ref.norm()
            ),
            fp16_coefficient_relative_l2=float(
                (coefficient_ref - fix_only_ref).norm() / fix_only_ref.norm()
            ),
            actual_bf16_vs_unrounded_relative_l2=float(
                (actual.double() - exact_scale_ref).norm() / exact_scale_ref.norm()
            ),
        ),
        artifacts={
            str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in directory.rglob("*.so")
        },
        results=records,
        device_tasks=task_records,
        rotating_graph_tasks=graph_task_records,
        profile_graph_timing=profile_graph_timing,
    )
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in {"device_tasks", "rotating_graph_tasks", "artifacts"}
            },
            indent=2,
        ),
        flush=True,
    )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--physical", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--copies", type=int, default=8)
    p.add_argument("--calls", type=int, default=16)
    p.add_argument("--samples", type=int, default=11)
    p.add_argument("--profile", action="store_true")
    a = p.parse_args()
    run(
        a.directory,
        physical=a.physical,
        output=a.output,
        copies=a.copies,
        calls=a.calls,
        samples=a.samples,
        profile=a.profile,
    )


if __name__ == "__main__":
    main()
