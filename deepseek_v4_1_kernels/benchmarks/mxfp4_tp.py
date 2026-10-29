"""Matched TP shard pipeline: router metadata, BF16 boundaries and local experts.

Input rows are already expert-major; permutation, combine and HCCL are excluded.
The plain baseline submits both projections per expert and shares one SwiGLU.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np


def build(args):
    from deepseek_v4_1_kernels.builders.ascendflow import build_operator
    from deepseek_v4_1_kernels.builders.mxfp4_grouped import build_grouped
    from deepseek_v4_1_kernels.config import V41

    d = V41.intermediate // args.tp
    for policy in args.policies:
        for name, k, n in (("up", V41.hidden, 2 * d), ("down", d, V41.hidden)):
            record = build_grouped(
                args.artifact / policy / name,
                experts=V41.experts,
                k=k,
                n=n,
                policy=policy,
                metadata=True,
            )
            parameters = {
                key: value
                for key, value in record["parameters"].items()
                if key not in {"E", "SEARCH_STEPS", "SWIZZLE"}
            }
            # Match the grouped entry's 20 mixed core groups on 910B3.
            build_operator(
                "mxfp4_gemm",
                args.artifact / policy / (name + "-plain"),
                GROUPS=20,
                **parameters,
            )


def run(args):
    from ascendflow.device import health_snapshot

    args.output.mkdir(parents=True, exist_ok=False)
    health = health_snapshot(args.physical, args.output)
    if args.build:
        build(args)
    import torch
    import torch.nn.functional as F
    import torch_npu  # noqa: F401
    from deepseek_v4_1_kernels.builders.mxfp4_grouped import pack_experts
    from deepseek_v4_1_kernels.config import V41
    from deepseek_v4_1_kernels.ops.mxfp4_grouped_gemm import (
        MXFP4GroupedGemm,
        MXFP4LocalExperts,
        MXFP4SwiGLU,
    )
    from deepseek_v4_1_kernels.ops.router import Router
    from deepseek_v4_1_kernels.runtime.ascendflow import TorchRuntime
    from deepseek_v4_1_kernels.tests.references.mxfp4_grouped import fixture, weight
    from torch_npu.profiler import ProfilerActivity, profile, tensorboard_trace_handler

    torch.npu.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(733)
    e, h, d = V41.experts, V41.hidden, V41.intermediate // args.tp
    router = Router()
    records, checks, artifacts = [], [], {}

    with TorchRuntime() as runtime:
        compact = MXFP4SwiGLU(runtime, args.activation / str(d) / "mxfp4_swiglu.so")
        for policy in args.policies:
            root = args.artifact / policy
            up = MXFP4GroupedGemm(
                runtime,
                root / "up/mxfp4_grouped_gemm_metadata.so",
                logical_k=h,
                logical_n=2 * d,
                metadata=True,
            )
            down = MXFP4GroupedGemm(
                runtime,
                root / "down/mxfp4_grouped_gemm_metadata.so",
                logical_k=d,
                logical_n=h,
                metadata=True,
            )
            plain_up = runtime.kernel(root / "up-plain/mxfp4_gemm.so", "mxfp4_gemm")
            plain_down = runtime.kernel(root / "down-plain/mxfp4_gemm.so", "mxfp4_gemm")
            for kernel in (
                up.kernel,
                down.kernel,
                plain_up,
                plain_down,
                compact.kernel,
            ):
                artifacts[str(kernel.library)] = hashlib.sha256(
                    kernel.library.read_bytes()
                ).hexdigest()

            shared_ids = np.linspace(0, e - 1, 6, dtype=int)
            separate_ids = np.linspace(0, e - 1, 36, dtype=int).reshape(6, 6)
            expert_ids = [
                int(x) for x in sorted(set(shared_ids) | set(separate_ids.flat))
            ]
            a, sa = fixture(len(expert_ids), 2 * d, h)
            b, sb = fixture(len(expert_ids), h, d, seed=29)

            def packed(codes, scales, k, n, storage_n):
                ph, sh = pack_experts(
                    zip(codes, scales),
                    n=n,
                    k=k,
                    count=len(expert_ids),
                    storage_n=storage_n,
                )
                p = torch.empty((e, ph.shape[1]), dtype=torch.int32, device="npu:0")
                s = torch.empty((e, sh.shape[1]), dtype=torch.float16, device="npu:0")
                for index, expert in enumerate(expert_ids):
                    p[expert].copy_(torch.from_numpy(ph[index]))
                    s[expert].copy_(torch.from_numpy(sh[index]))
                return p, s

            wa = packed(a, sa, h, 2 * d, up.storage_n)
            wb = packed(b, sb, d, h, down.storage_n)
            old = MXFP4LocalExperts(up, down, wa, wb, activation_op=compact)
            new = MXFP4LocalExperts(up, down, wa, wb)
            assert new.padded_intermediates
            kernel = new.activation_op.kernel
            artifacts[str(kernel.library)] = hashlib.sha256(
                kernel.library.read_bytes()
            ).hexdigest()
            workloads = (
                ((1, False), (6, False), (6, True), (33, False))
                if policy == "small"
                else ((512, False), (2048, False))
            )
            for tokens, disjoint in workloads:
                logits_h = np.full((tokens, e), -20, dtype=np.float32)
                for row in range(tokens):
                    logits_h[row, separate_ids[row] if disjoint else shared_ids] = 2
                logits = torch.from_numpy(logits_h).npu()
                live = torch.tensor([tokens], dtype=torch.int32, device="npu:0")
                first = router.grouped(logits, valid_rows=live)
                route_args = {
                    "valid_rows": live,
                    "ids_out": first.ids,
                    "weights_out": first.weights,
                    "counts_out": first.counts,
                    "offsets_out": first.offsets,
                    "order_out": first.order,
                    "metadata_out": first.metadata,
                    "workspace": router.workspace(logits),
                }
                counts = first.counts.cpu().numpy()
                ends = np.cumsum(counts)
                active = np.flatnonzero(counts)
                source = (
                    torch.randn((tokens * 6, h), dtype=torch.bfloat16, device="npu:0")
                    * 0.125
                )

                def invoke(backend):
                    routing = router.grouped(logits, **route_args)
                    x = source.to(torch.float16)
                    if backend != "plain":
                        result = (old if backend == "old" else new)(
                            x, metadata=routing.metadata
                        )
                    else:
                        gu = x.new_empty((len(x), up.storage_n))
                        begin = 0
                        for expert in active:
                            end = int(ends[expert])
                            plain_up(
                                A=x[begin:end],
                                P=wa[0][expert],
                                S2=wa[1][expert],
                                C=gu[begin:end],
                            )
                            begin = end
                        value = compact(gu[:, : 2 * d].contiguous())
                        value = F.pad(value, (0, down.storage_k - d))
                        result = x.new_empty((len(x), h))
                        begin = 0
                        for expert in active:
                            end = int(ends[expert])
                            plain_down(
                                A=value[begin:end],
                                P=wb[0][expert],
                                S2=wb[1][expert],
                                C=result[begin:end],
                            )
                            begin = end
                    return result.to(torch.bfloat16)

                expected = invoke("old")
                for name in ("new", "plain"):
                    assert torch.equal(invoke(name), expected), (policy, tokens, name)
                # Independent E2M1/FP64 reference for the first expert's first row.
                expert = int(active[0])
                index = expert_ids.index(expert)
                gu = (
                    source[:1].float().cpu().numpy().astype(np.float64)
                    @ weight(a[index], sa[index], h).astype(np.float64).T
                ).astype(np.float16)
                g, u = torch.from_numpy(gu).float().chunk(2, dim=-1)
                act = (F.silu(g.clamp(max=10)) * u.clamp(-10, 10)).half()
                reference = (
                    act.numpy().astype(np.float64)
                    @ weight(b[index], sb[index], d).astype(np.float64).T
                ).astype(np.float16)
                torch.testing.assert_close(
                    expected[:1].cpu(),
                    torch.from_numpy(reference).to(torch.bfloat16),
                    rtol=0.008,
                    atol=0.04,
                )
                checks.append(
                    {
                        "policy": policy,
                        "tokens": tokens,
                        "active": len(active),
                        "eager_equal": True,
                        "reference_rows": 1,
                    }
                )

                if policy == "small" and tokens == 6 and not disjoint:
                    for name in ("old", "new"):
                        directory = args.output / f"trace-{name}"
                        with profile(
                            activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
                            on_trace_ready=tensorboard_trace_handler(str(directory)),
                        ):
                            invoke(name)
                            torch.npu.synchronize()
                        tasks = list(
                            csv.DictReader(
                                next(directory.rglob("task_time.csv")).open()
                            )
                        )
                        task_names = [
                            t["kernel_name"] for t in tasks if t["kernel_name"] != "N/A"
                        ]
                        if name == "new":
                            assert len(task_names) == 6, task_names
                            assert task_names.count("mxfp4_grouped_gemm_metadata") == 2
                            assert task_names.count("mxfp4_swiglu") == 1
                        checks.append({"backend": name, "tasks": task_names})

                graphs, outputs = {}, {}
                for name in ("old", "new", "plain"):
                    stream = torch.npu.Stream()
                    stream.wait_stream(torch.npu.current_stream())
                    with torch.npu.stream(stream):
                        invoke(name)
                        stream.synchronize()
                        graph = torch.npu.NPUGraph()
                        with torch.npu.graph(graph, stream=stream):
                            outputs[name] = invoke(name)
                    graphs[name] = graph
                    for _ in range(5):
                        graph.replay()
                torch.npu.synchronize()
                for name in outputs:
                    assert torch.equal(outputs[name], expected), (name, "graph")
                samples = []
                for trial in range(3):
                    events = []
                    for repeat in range(args.repeats):
                        names = ("old", "new", "plain")
                        for name in names if (trial + repeat) % 2 == 0 else names[::-1]:
                            start, stop = (
                                torch.npu.Event(enable_timing=True) for _ in range(2)
                            )
                            start.record()
                            graphs[name].replay()
                            stop.record()
                            events.append((name, start, stop))
                    torch.npu.synchronize()
                    times = {name: [] for name in graphs}
                    for name, start, stop in events:
                        times[name].append(start.elapsed_time(stop) * 1000)
                    samples.append(
                        {
                            name: {"median_us": median(t), "samples_us": t}
                            for name, t in times.items()
                        }
                    )
                medians = {
                    name + "_us": median(t[name]["median_us"] for t in samples)
                    for name in graphs
                }
                record = {
                    "policy": policy,
                    "tokens": tokens,
                    "routed_rows": tokens * 6,
                    "active": len(active),
                    "disjoint": disjoint,
                    **medians,
                    "trials": samples,
                }
                records.append(record)
                print(
                    json.dumps({k: v for k, v in record.items() if k != "trials"}),
                    flush=True,
                )
                if policy == "small" and tokens == 6 and not disjoint:
                    # Reuse the captured graph while changing routes and input.
                    pointer = outputs["new"].data_ptr()
                    for ids in (expert_ids[-6:], expert_ids[:6], []):
                        logits_h.fill(-20)
                        logits_h[:, ids] = 2
                        live.fill_(tokens if ids else 0)
                        logits.copy_(torch.from_numpy(logits_h))
                        source.normal_(0, 0.125)
                        expected = invoke("old")
                        graphs["new"].replay()
                        torch.npu.synchronize()
                        assert torch.equal(outputs["new"], expected)
                        assert outputs["new"].data_ptr() == pointer
                        checks.append({"graph_updated_experts": ids, "equal": True})
                    live.fill_(tokens)
                    logits_h.fill(-20)
                    logits_h[:, shared_ids] = 2
                    logits.copy_(torch.from_numpy(logits_h))
                    router.grouped(logits, **route_args)
                    gu = source.new_empty((len(source), 2 * d), dtype=torch.float16)
                    act = source.new_empty((len(source), d), dtype=torch.float16)
                    x = source.half()
                    new(x, metadata=first.metadata, gate_up=gu, activation=act)
                    gu_expected = up(x, *wa, metadata=first.metadata)
                    assert torch.equal(gu, gu_expected)
                    assert torch.equal(act, compact(gu_expected))
                    checks.append({"logical_preallocated_intermediates": "equal"})

    (args.output / "result.json").write_text(
        json.dumps(
            {
                "health": health,
                "tp": args.tp,
                "artifacts": artifacts,
                "checks": checks,
                "cases": records,
                "timing": "Graph device-event span; router metadata + BF16 boundaries + both projections + SwiGLU + intermediate copies; already sorted rows; no combine/HCCL",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument("--tp", type=int, default=8, choices=(2, 4, 8))
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument(
        "--build", action="store_true", help="explicitly build the projection artifacts"
    )
    parser.add_argument(
        "--activation",
        type=Path,
        default=Path("deepseek_v4_1_kernels/build/af/mxfp4_swiglu"),
    )
    parser.add_argument(
        "--policies", nargs="+", choices=("small", "large"), default=("small", "large")
    )
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
