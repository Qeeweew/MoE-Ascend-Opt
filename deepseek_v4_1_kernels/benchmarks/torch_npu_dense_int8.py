"""910B dense sweep with optional precompiled AscendFlow group-W8A8 kernels.

Example (no model, checkpoint, compilation, or server startup):
  ASCEND_RT_VISIBLE_DEVICES=2 ASCEND_DEVICE_ID=0 python -m \
    deepseek_v4_1_kernels.benchmarks.torch_npu_dense_int8 --physical 2 \
    --output runs/dense_int8/torch_npu_8192.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import torch
import torch_npu


def sample_output(output, rows, columns):
    return output.index_select(0, rows).index_select(1, columns).float().cpu()


def measure(call, calls, samples, weight_copies):
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for index in range(max(3, weight_copies)):
            last = call(index % weight_copies)
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        for index in range(calls):
            last = call(index % weight_copies)
    with torch.npu.stream(stream):
        for _ in range(3):
            graph.replay()
    stream.synchronize()
    timings = []
    for _ in range(samples):
        start, stop = (torch.npu.Event(enable_timing=True) for _ in range(2))
        with torch.npu.stream(stream):
            start.record()
            graph.replay()
            stop.record()
        stop.synchronize()
        timings.append(start.elapsed_time(stop) * 1000 / calls)
    return timings, graph, last


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument("--k", type=int, default=8192)
    parser.add_argument("--n", type=int, default=8192)
    parser.add_argument(
        "--m",
        type=int,
        nargs="+",
        default=[1, 6, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192],
    )
    parser.add_argument("--samples", type=int, default=11)
    parser.add_argument("--calls", type=int, default=16)
    parser.add_argument(
        "--group-builds",
        type=Path,
        nargs="+",
        default=[],
        help="Immutable W8A8 build directories, one for each requested M",
    )
    parser.add_argument(
        "--weight-copies",
        type=int,
        default=1,
        help="Rotate distinct weight allocations between captured calls",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=[
            "bf16_nd",
            "bf16_nz",
            "w8a8_channel_nd",
            "w8a8_channel_nz",
            "w8a8_dynamic_channel_nz",
            "w8a16_g128_nd",
            "w8a16_g128_nz",
        ],
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != str(args.physical):
        raise ValueError(
            "Bind exactly the selected physical NPU before launching Python"
        )
    if min(args.m) <= 0 or args.k % 128 or args.n % 32:
        raise ValueError(
            "Positive M, K multiple of 128, N multiple of 32; no input padding"
        )
    if args.weight_copies < 1 or args.weight_copies > 32:
        raise ValueError("weight-copies must be between 1 and 32")
    if args.calls < args.weight_copies or args.calls % args.weight_copies:
        raise ValueError("calls must be a positive multiple of weight-copies")
    if args.samples < 1:
        raise ValueError("samples must be positive")
    builds = {}
    for directory in args.group_builds:
        identity = json.loads((directory / "identity.json").read_text())
        p = identity["parameters"]
        if p["N"] != args.n or p["K"] != args.k or p["M"] in builds:
            raise ValueError("group build shapes must match N/K with unique M")
        builds[p["M"]] = (directory, identity)
    if any("group" in method for method in args.methods) and set(builds) != set(args.m):
        raise ValueError("group methods require exactly one build per requested M")
    health = subprocess.check_output(["npu-smi", "info"], text=True)
    if (
        f"No running processes found in NPU {args.physical}" not in health
        or health.count("OK") < 8
    ):
        raise RuntimeError("Target device is busy or a device is unhealthy")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".health-before.txt").write_text(health)
    torch.set_num_threads(4)
    torch.manual_seed(20261029)
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    k, n, groups = args.k, args.n, args.k // 128
    weights_cpu = (torch.randn((n, k), dtype=torch.float32) / k**0.5).bfloat16()
    inputs_cpu = torch.randn((max(args.m), k), dtype=torch.bfloat16)
    weights = weights_cpu.npu()
    inputs = inputs_cpu.npu()
    qchannel, channel_scale = torch_npu.npu_dynamic_quant(weights)
    group_values = weights.float().reshape(n, groups, 128)
    group_scale = (group_values.abs().amax(-1) / 127).bfloat16()
    qgroup = (
        (group_values / group_scale.float().unsqueeze(-1))
        .round()
        .clamp(-127, 127)
        .to(torch.int8)
        .reshape(n, k)
    )
    del group_values
    matrices = {
        "bf16_nd": weights.t(),
        "bf16_nz": torch_npu.npu_format_cast(weights.t().contiguous(), 29),
        "w8a8_channel_nd": qchannel.t(),
        "w8a8_channel_nz": torch_npu.npu_format_cast(qchannel.t().contiguous(), 29),
        "w8a16_g128_nd": qgroup.t(),
        "w8a16_g128_nz": torch_npu.npu_format_cast(qgroup.t().contiguous(), 29),
    }
    pools = {}
    for name, matrix in matrices.items():
        copies = [matrix]
        for _ in range(args.weight_copies - 1):
            # Preserve the same transpose / NZ layout at every distinct address.
            copies.append(
                matrix.t().contiguous().clone().t()
                if name.endswith("_nd")
                else matrix.clone()
            )
        pools[name] = copies
    scales = {
        "w8a16_g128_nd": group_scale.t(),
        "w8a16_g128_nz": group_scale.t().contiguous(),
    }
    columns_cpu = torch.linspace(0, n - 1, 17).long().unique()
    columns = columns_cpu.npu()
    reference_weights = weights_cpu[columns_cpu].double()
    reference_qchannel = qchannel.index_select(0, columns).cpu().to(torch.int64)
    reference_channel_scale = channel_scale.index_select(0, columns).cpu().double()
    reference_group = qgroup.index_select(0, columns).float().reshape(-1, groups, 128)
    reference_group_scale = group_scale.index_select(0, columns).float()
    reference_group = (
        (reference_group * reference_group_scale.unsqueeze(-1))
        .bfloat16()
        .cpu()
        .double()
        .reshape(-1, k)
    )
    report = {
        "physical": args.physical,
        "logical": 0,
        "device": torch.npu.get_device_name(0),
        "torch": str(torch.__version__),
        "torch_npu": str(torch_npu.__version__),
        "k": k,
        "n": n,
        "w8a16_group_size": 128,
        "calls_per_graph": args.calls,
        "metric": "median NPU Graph event stream span per call; not isolated kernel-task latency",
        "weight_copies": args.weight_copies,
        "weight_cache_policy": "fixed weight address"
        if args.weight_copies == 1
        else "round-robin distinct allocations within every graph replay",
        "throughput": "2*M*N*K / time; INT8xINT8 unit is TOPS, floating Cube unit is TFLOPS",
        "rated_peak": {"int8_tops": 589.824, "fp16_bf16_tflops": 294.912},
        "bandwidth": "logical bytes / time, including one read of inputs and weights/scales and one output write; not a measured HBM counter",
        "excluded": [
            "weight quantization",
            "startup weight layout conversion",
            "host-to-device transfer",
        ],
        "activation_quantization": "included in methods with dynamic in their name",
        "group_builds": {
            str(m): dict(directory=str(d), identity=i) for m, (d, i) in builds.items()
        },
        "cases": [],
    }
    group_pools = {}
    group_scales = {}
    group_weights_cpu = {}
    for _, identity in builds.values():
        p = identity["parameters"]
        g, layout = p["GROUP_SIZE"], p["WEIGHT_LAYOUT"]
        if (g, layout) in group_pools:
            continue
        from deepseek_v4_1_kernels.ops.w8a8 import quantize_weight_group

        qw_cpu, sw_cpu = quantize_weight_group(weights_cpu, g)
        ws = []
        for _ in range(args.weight_copies):
            qw = qw_cpu.npu()
            ws.append(torch_npu.npu_format_cast(qw, 29) if layout == "NZ" else qw)
        group_pools[g, layout] = ws
        group_scales[g] = sw_cpu.npu()
        group_weights_cpu[g] = (qw_cpu, sw_cpu)
    started = time.perf_counter()
    for m in args.m:
        x = inputs[:m]
        qx, sx = torch_npu.npu_dynamic_quant(x)
        row_cpu = torch.linspace(0, m - 1, min(8, m)).long().unique()
        rows = row_cpu.npu()
        x_reference = inputs_cpu[row_cpu].double()
        qx_reference = qx.index_select(0, rows).cpu().to(torch.int64)
        sx_reference = sx.index_select(0, rows).cpu().double()
        references = {
            "bf16": x_reference @ reference_weights.t(),
            "w8a8": (qx_reference @ reference_qchannel.t()).double()
            * sx_reference[:, None]
            * reference_channel_scale[None, :],
            "w8a16": x_reference @ reference_group.t(),
        }
        prepared_group = None
        if m in builds:
            from deepseek_v4_1_kernels.ops.w8a8 import W8A8Group
            from deepseek_v4_1_kernels.tests.references.w8a8 import (
                grouped_reference,
                quantize_group,
            )

            directory, identity = builds[m]
            params = identity["parameters"]
            op = W8A8Group(
                group_size=params["GROUP_SIZE"],
                weight_layout=params["WEIGHT_LAYOUT"],
                activation_scale_multiplier=params["ACTIVATION_SCALE_MULTIPLIER"],
            )
            g = op.group_size
            layout = identity["parameters"]["WEIGHT_LAYOUT"]
            prepared_group = op.bind(x, group_pools[g, layout][0], group_scales[g])
            prepared_group.quantize()
            group_gemms = [
                op.gemm.bind(
                    prepared_group.quantized_input,
                    w,
                    prepared_group.input_scales,
                    group_scales[g],
                    prepared_group.output,
                )
                for w in group_pools[g, layout]
            ]
            qr, sr = quantize_group(
                inputs_cpu[row_cpu], g, scale_multiplier=op.activation_scale_multiplier
            )
            torch.testing.assert_close(
                prepared_group.quantized_input[rows].cpu(), qr, rtol=0, atol=0
            )
            torch.testing.assert_close(
                prepared_group.input_scales[:, rows].cpu(), sr, rtol=0, atol=0
            )
            qw_cpu, sw_cpu = group_weights_cpu[g]
            references["group"] = grouped_reference(
                qr,
                qw_cpu[columns_cpu],
                sr,
                sw_cpu[:, columns_cpu],
                group_size=g,
                activation_scale_multiplier=op.activation_scale_multiplier,
                fix_partial=True,
                fp16_coefficient=True,
                dtype=torch.float64,
            )
        for name in args.methods:
            record = {"m": m, "method": name}
            try:
                if name in {"w8a8_group", "w8a8_dynamic_group"}:

                    def call(index=0):
                        if "dynamic" in name:
                            prepared_group.quantize()
                        group_gemms[index]()
                        return prepared_group.output

                    reference = references["group"]
                    weight_bytes = n * k + 2 * n * (k // g)
                    logical_bytes = weight_bytes + m * k + 2 * m * (k // g) + 2 * m * n
                    if "dynamic" in name:
                        logical_bytes += 3 * m * k + 2 * m * (k // g)
                    record.update(
                        group_size=g,
                        layout=layout,
                        implementation=params["IMPLEMENTATION"],
                        activation_scale_multiplier=op.activation_scale_multiplier,
                    )
                elif name.startswith("bf16"):
                    bs = pools[name]

                    def call(index=0):
                        return torch.mm(x, bs[index])

                    reference = references["bf16"]
                    weight_bytes = 2 * n * k
                    logical_bytes = weight_bytes + 2 * (m * k + m * n)
                elif name.startswith("w8a8"):
                    bs = pools[name.replace("w8a8_dynamic_channel", "w8a8_channel")]
                    if "dynamic" in name:

                        def call(index=0):
                            aq, a_scale = torch_npu.npu_dynamic_quant(x)
                            return torch_npu.npu_quant_matmul(
                                aq,
                                bs[index],
                                channel_scale,
                                pertoken_scale=a_scale,
                                output_dtype=torch.bfloat16,
                            )
                    else:

                        def call(index=0):
                            return torch_npu.npu_quant_matmul(
                                qx,
                                bs[index],
                                channel_scale,
                                pertoken_scale=sx,
                                output_dtype=torch.bfloat16,
                            )

                    reference = references["w8a8"]
                    weight_bytes = n * k + 4 * n
                    logical_bytes = weight_bytes + m * k + 4 * m + 2 * m * n
                    if "dynamic" in name:
                        logical_bytes += 2 * m * k + m * k + 4 * m
                elif name.startswith("w8a16"):
                    bs, s = pools[name], scales[name]

                    def call(index=0):
                        return torch_npu.npu_weight_quant_batchmatmul(
                            x, bs[index], s, antiquant_group_size=128
                        )

                    reference = references["w8a16"]
                    weight_bytes = n * k + 2 * n * groups
                    logical_bytes = weight_bytes + 2 * (m * k + m * n)
                else:
                    raise ValueError(name)
                # An independent CPU dot on selected full-K rows/columns checks
                # scale application as well as captured output correctness.
                eager = call()
                torch.npu.synchronize()
                eager_sample = sample_output(eager, rows, columns).double()
                error = float(
                    torch.linalg.vector_norm(eager_sample - reference)
                    / torch.linalg.vector_norm(reference)
                )
                if not torch.isfinite(eager_sample).all() or error > 0.01:
                    raise AssertionError(
                        f"CPU reference relative L2 {error} exceeds 1%"
                    )
                calls = args.calls
                timings, graph, captured = measure(
                    call, calls, args.samples, args.weight_copies
                )
                captured_sample = sample_output(captured, rows, columns).double()
                graph_error = float(
                    torch.linalg.vector_norm(captured_sample - reference)
                    / torch.linalg.vector_norm(reference)
                )
                if not torch.equal(captured_sample, eager_sample):
                    raise AssertionError("Graph output differs from eager")
                # The captured graph must consume an in-place update, not stale input.
                updated_input = (
                    prepared_group.quantized_input
                    if name == "w8a8_group"
                    else qx
                    if name.startswith("w8a8") and "dynamic" not in name
                    else x
                )
                updated_input.neg_()
                try:
                    graph.replay()
                    torch.npu.synchronize()
                    updated_sample = sample_output(captured, rows, columns).double()
                    torch.testing.assert_close(
                        updated_sample, -eager_sample, rtol=0, atol=0
                    )
                finally:
                    updated_input.neg_()
                    if prepared_group is not None:
                        prepared_group.quantize()
                us = statistics.median(timings)
                record.update(
                    status="passed",
                    graph_us_median=us,
                    graph_us_min=min(timings),
                    graph_us_max=max(timings),
                    samples_us=timings,
                    calls_per_graph=calls,
                    cpu_reference_relative_l2=error,
                    graph_reference_relative_l2=graph_error,
                    original_bf16_relative_l2=float(
                        torch.linalg.vector_norm(eager_sample - references["bf16"])
                        / torch.linalg.vector_norm(references["bf16"])
                    ),
                    updated_graph=True,
                    weight_bytes=weight_bytes,
                    logical_bytes=logical_bytes,
                    weight_effective_GBs=weight_bytes / us / 1000,
                    logical_effective_GBs=logical_bytes / us / 1000,
                    throughput_T=2 * m * n * k / us / 1e6,
                    throughput_unit="TOPS" if name.startswith("w8a8") else "TFLOPS",
                    rated_mfu=(2 * m * n * k / us / 1e6)
                    / (589.824 if name.startswith("w8a8") else 294.912),
                )
                del graph, captured, eager
            except Exception as error:
                record.update(status="rejected", error=str(error))
            report["cases"].append(record)
            report["elapsed_seconds"] = time.perf_counter() - started
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(
                json.dumps(
                    {
                        key: value
                        for key, value in record.items()
                        if key not in ("samples_us",)
                    }
                ),
                flush=True,
            )
            gc.collect()
    report["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if any(case["status"] != "passed" for case in report["cases"]):
        raise SystemExit("One or more benchmark methods failed qualification; see JSON")


if __name__ == "__main__":
    main()
