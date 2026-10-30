"""Local EP/TP/EP+TP arithmetic and the real SGLang runner-input adapter."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import numpy as np
from deepseek_v4_1_kernels.builders.mxfp4_grouped import (
    build_grouped,
    pack_experts,
    shard_expert,
)
from deepseek_v4_1_kernels.tests.references.mxfp4_grouped import fixture, weight


def reference(torch, x, w13, w2, ends):
    result = torch.zeros((len(x), w2[0].shape[0]), dtype=torch.float16)
    begin = 0
    for a, b, end in zip(w13, w2, ends):
        gu = torch.from_numpy(
            (x[begin:end].astype(np.float64) @ a.astype(np.float64).T).astype(
                np.float16
            )
        ).float()
        gate, up = gu.chunk(2, dim=-1)
        value = (
            torch.nn.functional.silu(gate.clamp(max=10)) * up.clamp(-10, 10)
        ).half()
        result[begin:end] = (value.double() @ torch.from_numpy(b).double().T).half()
        begin = end
    return result


def run(args):
    from ascendflow.device import health_snapshot

    args.output.mkdir(parents=True, exist_ok=False)
    health = health_snapshot(args.physical, args.output)
    # Native artifacts cover TP1/2/4/8 for H128/I256, without storage padding.
    if args.build:
        shapes = {(128, 2 * (256 // tp)) for tp in (1, 2, 4, 8)}
        shapes |= {(256 // tp, 128) for tp in (1, 2, 4, 8)}
        for k, n in sorted(shapes):
            build_grouped(
                args.artifact / f"{k}-{n}", experts=2, k=k, n=n, metadata=args.metadata
            )

    import torch
    import torch_npu  # noqa: F401
    from ascendflow import TorchRuntime
    from deepseek_v4_1_kernels.ops.mxfp4_grouped_gemm import (
        MXFP4GroupedGemm,
        MXFP4LocalExperts,
    )
    from moe_ascend_npu.patches.mxfp4_grouped_method import AscendFlowMXFP4RunnerCore

    # Follow SGLang's normal quantization import order before its runner module.
    importlib.import_module("sglang.srt.layers.quantization.base_config")
    from sglang.srt.layers.moe.moe_runner.ascend import AscendRunnerInput

    torch.npu.set_device(0)
    c13, s13 = fixture(3, 512, 128)
    c2, s2 = fixture(3, 128, 256, seed=29)
    local_ids = (2, 0)
    ends = [6, 39]
    rng = np.random.default_rng(113)
    xh = (rng.standard_normal((39, 128)) / 8).astype(np.float16)
    xh[:2] = np.array([32, -32])[:, None]
    x = torch.from_numpy(xh).npu()
    gl = torch.tensor(ends, dtype=torch.int64, device="npu:0")
    records = []
    routing = gl
    if args.metadata:
        from deepseek_v4_1_kernels.runtime.native import load_library

        load_library()
        routing = gl.new_empty(4 * 3)
        torch.ops.dsv41.mxfp4_metadata(gl, routing, len(x))

    with TorchRuntime() as runtime:
        for tp in (1, 2, 4, 8):
            partials, references = [], []
            for rank in range(tp):
                parts = [
                    shard_expert(c13[e], s13[e], c2[e], s2[e], tp_rank=rank, tp_size=tp)
                    for e in local_ids
                ]
                width = 256 // tp
                op1 = MXFP4GroupedGemm(
                    runtime,
                    logical_k=128,
                    logical_n=2 * width,
                    metadata=args.metadata,
                    experts=2,
                )
                op2 = MXFP4GroupedGemm(
                    runtime,
                    logical_k=width,
                    logical_n=128,
                    metadata=args.metadata,
                    experts=2,
                )
                a, b = zip(*parts)
                pa, sa = pack_experts(a, n=2 * width, k=128, count=2, storage_n=op1.n)
                pb, sb = pack_experts(b, n=128, k=width, count=2, storage_n=op2.n)
                local = MXFP4LocalExperts(
                    op1,
                    op2,
                    (torch.from_numpy(pa).npu(), torch.from_numpy(sa).npu()),
                    (torch.from_numpy(pb).npu(), torch.from_numpy(sb).npu()),
                )
                wh13 = [weight(*pair, 128) for pair in a]
                wh2 = [weight(*pair, width) for pair in b]
                expected = reference(torch, xh, wh13, wh2, ends)
                actual = local(x, routing).cpu()
                torch.testing.assert_close(actual, expected, rtol=0.003, atol=0.003)
                if args.metadata and tp == 1:
                    from collections import Counter

                    from torch_npu.profiler import (
                        ProfilerActivity,
                        profile,
                        tensorboard_trace_handler,
                    )

                    trace_dir = args.output / "metadata-once"
                    with profile(
                        activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
                        on_trace_ready=tensorboard_trace_handler(str(trace_dir)),
                    ):
                        local(x, routing)
                        torch.npu.synchronize()
                    paths = list(trace_dir.rglob("trace_view.json"))
                    assert len(paths) == 1, paths
                    events = json.loads(paths[0].read_text())
                    calls = Counter(
                        event.get("name") for event in events if event.get("ph") == "X"
                    )
                    assert calls["dsv41::mxfp4_metadata"] == 0, calls
                    import csv

                    details = next(trace_dir.rglob("kernel_details.csv"))
                    with details.open() as stream:
                        kernels = Counter(row["Name"] for row in csv.DictReader(stream))
                    assert (
                        sum(v for k, v in kernels.items() if "mxfp4_grouped_gemm" in k)
                        == 2
                    ), kernels
                    assert (
                        sum(v for k, v in kernels.items() if "mxfp4_swiglu" in k) == 1
                    ), kernels
                partials.append(actual.float())
                references.append(expected.float())
                records.append(
                    {
                        "tp": tp,
                        "rank": rank,
                        "ep_local_ids": local_ids,
                        "max_abs_error": float((actual - expected).abs().max()),
                    }
                )

                # Real SGLang type-0/type-1 inputs, BF16 boundary and changing Graph routes.
                if rank == 0:
                    core = AscendFlowMXFP4RunnerCore(local)
                    bf16 = x.to(torch.bfloat16)
                    for group_type in (0, 1):
                        groups = (
                            gl.clone()
                            if group_type == 0
                            else torch.tensor(
                                [6, 33], dtype=torch.int64, device="npu:0"
                            )
                        )
                        inp = AscendRunnerInput(
                            hidden_states=bf16,
                            hidden_states_scale=None,
                            expert_tokens=groups,
                            group_list_type=group_type,
                        )
                        core.run(inp)
                        torch.npu.synchronize()
                        graph = torch.npu.NPUGraph()
                        with torch.npu.graph(graph):
                            out = core.run(inp).hidden_states
                        pointer = out.data_ptr()
                        for split in (0, 6, 39):
                            route = (
                                [split, 39] if group_type == 0 else [split, 39 - split]
                            )
                            groups.copy_(torch.tensor(route, dtype=torch.int64))
                            graph.replay()
                            expected_bf16 = reference(
                                torch,
                                bf16.cpu().float().numpy().astype(np.float16),
                                wh13,
                                wh2,
                                [split, 39],
                            ).to(torch.bfloat16)
                            torch.testing.assert_close(
                                out.cpu(), expected_bf16, rtol=0.01, atol=0.02
                            )
                            assert out.data_ptr() == pointer
                        records.append(
                            {
                                "tp": tp,
                                "adapter_group_type": group_type,
                                "graph_splits": [0, 6, 39],
                            }
                        )
            # Reduction can cancel large FP16 partials. Propagate each partial's
            # error budget instead of applying relative tolerance to the small sum.
            summed, expected_sum = sum(partials), sum(references)
            budget = 0.003 * (sum(r.abs() for r in references) + tp)
            assert bool(((summed - expected_sum).abs() <= budget).all())
            relative = float(
                torch.linalg.vector_norm(summed - expected_sum)
                / torch.linalg.vector_norm(expected_sum).clamp_min(1e-6)
            )
            assert relative < 0.003, relative
            if tp == 1:
                full = sum(references)
            else:
                # Different FP16 partial rounding is allowed at a TP boundary.
                relative = float(
                    torch.linalg.vector_norm(summed - full)
                    / torch.linalg.vector_norm(full).clamp_min(1e-6)
                )
                assert relative < 0.003, relative
        torch.npu.synchronize()
    record = {
        "status": "passed",
        "health": health,
        "cases": records,
        "scope": "single-NPU local EP/TP shard simulation and SGLang core; no HCCL/dispatch deployment",
    }
    (args.output / "device.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"status": "passed", "cases": len(records)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--metadata", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
