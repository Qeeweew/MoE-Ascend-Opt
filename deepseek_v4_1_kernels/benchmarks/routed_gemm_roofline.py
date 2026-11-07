"""Native MXFP4 matched-route roofline workload, suitable for msprof op.

The byte ledger records issued traffic, not physical HBM transactions. Collect
Memory/Roofline PMU alongside it to distinguish GM/L2 traffic from HBM traffic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument("--k", type=int, default=5120)
    parser.add_argument("--n", type=int, default=4608)
    parser.add_argument("--experts", type=int, default=48)
    parser.add_argument("--cases", nargs="+", default=["6:6:balanced", "36:26:balanced", "288:48:balanced", "288:6:balanced", "288:48:hot", "3072:48:balanced", "12288:48:balanced"])
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--block-m", type=int, default=0)
    parser.add_argument("--capacity-factor", type=int, default=1,
                        help="EP conservative input capacity / valid local rows (8 reproduces EP8 Graph capacity)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.capacity_factor < 1 or args.samples < 1:
        raise ValueError("positive sample count and capacity factor required")
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != str(args.physical) or os.environ.get("ASCEND_DEVICE_ID") != "0":
        raise ValueError("explicit physical-to-logical-zero mapping required")
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    import torch_npu  # noqa: F401
    from deepseek_v4_1_kernels.ops.quant_grouped_gemm import NativeGroupedGemm
    from deepseek_v4_1_kernels.builders.mxfp4_grouped import pack_experts
    from deepseek_v4_1_kernels.tests.references.mxfp4_grouped import fixture, weight
    from deepseek_v4_1_kernels.paths import native_library_path
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    op = NativeGroupedGemm(args.k, args.n, experts=args.experts, block_m=args.block_m)
    codes, exponents = fixture(1, args.n, args.k)
    packed, scales = pack_experts(zip(codes, exponents), n=args.n, k=args.k, count=1,
        panel_k=op.params["PANEL_K"], block_n=op.params["PACK_N"], compact_scales=True)
    reference = weight(codes[0], exponents[0], args.k)
    p, s = [torch.from_numpy(v).npu().expand(args.experts, -1).contiguous() for v in (packed, scales)]
    eviction = torch.empty(512 * 1024**2, dtype=torch.uint8, device="npu:0")
    lib = native_library_path()
    report = dict(library=str(lib), sha256=hashlib.sha256(lib.read_bytes()).hexdigest(),
        physical=args.physical, experts=args.experts, peak_fp16_TFLOPS=294.912,
        timing="one bound native GEMM per Graph replay; 512 MiB preceding eviction; NPU events",
        included="weight/scale loads, FP4 decode, GM panel handoff, A/C, Cube",
        excluded="packing, transfers, route preparation, eviction, activation, communication",
        byte_ledger="issued bytes, includes L2 hits; not measured HBM bytes", records=[])
    rng = np.random.default_rng(1729)
    for case in args.cases:
        rows, active, distribution = case.split(":")
        rows, active = int(rows), int(active)
        if not 1 <= active <= min(rows, args.experts):
            raise ValueError("invalid active experts")
        counts = np.bincount(np.arange(rows) % active, minlength=args.experts)
        if distribution == "hot":
            counts[:] = 0
            counts[:active] = 1
            if active == 1:
                counts[0] = rows
            else:
                counts[0] += (rows - active) * 9 // 10
                for i in range(rows - int(counts.sum())):
                    counts[1 + i % (active - 1)] += 1
        elif distribution != "balanced":
            raise ValueError("distribution must be balanced or hot")
        values, begin = [active, rows, 0, 1], 0
        for expert, count in enumerate(counts):
            if count:
                values.extend([expert, begin, int(count), 0])
            begin += int(count)
        values += [-1] * (4 * (args.experts + 1) - len(values))
        routing = torch.tensor(values, dtype=torch.int64, device="npu:0")
        capacity = rows * args.capacity_factor
        source = (rng.standard_normal((capacity, args.k)) * 0.125).astype(np.float16)
        x = torch.from_numpy(source).npu()
        out = x.new_empty((capacity + 7, args.n)).fill_(123)
        target = out[:capacity]
        invoke = op.bind(x, p, s, routing, out=target,
                         max_expert_rows=capacity if args.capacity_factor > 1 else int(counts.max()),
                         mean_expert_rows=rows / args.experts)
        eviction.zero_()
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        # msprof kernel replay snapshots on the ACL default stream.
        torch.npu.synchronize()
        with torch.npu.stream(stream):
            invoke()
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                invoke()
        stream.synchronize()
        times = []
        for sample in range(args.samples):
            eviction.zero_()
            torch.npu.synchronize()
            start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
            start.record()
            graph.replay()
            end.record()
            torch.npu.synchronize()
            times.append(start.elapsed_time(end) * 1000)
        selected = np.unique(np.linspace(0, rows - 1, min(rows, 17), dtype=int))
        actual = target.cpu().numpy()
        assert np.isfinite(actual[:rows]).all()
        expected = (source[selected].astype(np.float64) @ reference.astype(np.float64).T).astype(np.float16)
        np.testing.assert_allclose(actual[selected], expected, rtol=0.002, atol=0.002)
        np.testing.assert_array_equal(out[rows:].cpu().numpy(), 123)
        params = invoke.params
        bm, bn = params["BM"], params["BN"]
        visits = sum((int(v) + bm - 1) // bm for v in counts)
        padded_rows = sum(((min(bm, int(v) - offset) + 15) // 16) * 16 for v in counts for offset in range(0, int(v), bm))
        k, n = args.k, args.n
        record = dict(case=case, k=k, n=n, capacity=capacity, counts=counts.tolist(), params=params,
            median_us=statistics.median(times), samples_us=times,
            effective_flops=2 * rows * k * n, padded_cube_flops=2 * padded_rows * k * n,
            unique_weight_bytes=active * k * n * 17 // 32,
            issued_weight_bytes=visits * k * n * 17 // 32,
            issued_panel_write_read_bytes=visits * k * n * 4,
            issued_a_bytes=rows * k * 2 * (n // bn), issued_c_bytes=rows * n * 2,
            expert_tile_visits=visits, checked_rows=len(selected), graph=True)
        record["issued_total_bytes"] = sum(record[key] for key in ("issued_weight_bytes", "issued_panel_write_read_bytes", "issued_a_bytes", "issued_c_bytes"))
        record["effective_intensity_flops_per_issued_byte"] = record["effective_flops"] / record["issued_total_bytes"]
        record["padded_intensity_flops_per_issued_byte"] = record["padded_cube_flops"] / record["issued_total_bytes"]
        report["records"].append(record)
        (args.output / "workload.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({k: record[k] for k in ("case", "median_us", "params")}), flush=True)
    report["status"] = "passed"
    (args.output / "workload.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
