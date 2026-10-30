"""Native TP8 projections against the same-shape sequential expert GEMMs.

Both backends consume the same exact-size compressed weights and FP16 tensors.
Metadata is an already-produced router output; no AICPU preparation is hidden.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np


def metadata_tensor(torch, experts, ids, counts, device):
    table = np.zeros(4 * (experts + 1), dtype=np.int64)
    active = [(e, c) for e, c in zip(ids, counts) if c]
    table[:4] = [len(active), sum(counts), 0, 1]
    begin = 0
    for index, (expert, rows) in enumerate(active):
        table[4 * (index + 1) : 4 * (index + 2)] = [expert, begin, rows, 0]
        begin += rows
    return torch.from_numpy(table).to(device)


def run(args):
    from ascendflow.device import health_snapshot

    args.output.mkdir(parents=True, exist_ok=False)
    health = health_snapshot(args.physical, args.output)
    import torch
    import torch_npu  # noqa: F401
    from ascendflow import TorchRuntime
    from deepseek_v4_1_kernels.builders.mxfp4_grouped import pack_experts
    from deepseek_v4_1_kernels.ops.mxfp4_grouped_gemm import (
        MXFP4GroupedGemm,
        native_policy,
    )
    from deepseek_v4_1_kernels.tests.references.mxfp4_grouped import fixture, weight

    torch.npu.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(809)
    experts, ids = 384, [0, 76, 153, 229, 306, 383]
    checks, cases = [], []
    with TorchRuntime() as runtime:
        for policy in args.policies:
            for projection, k, n in (("up", 5120, 576), ("down", 288, 5120)):
                if projection not in args.projections:
                    continue
                root = args.artifact / policy
                grouped = MXFP4GroupedGemm(
                    runtime,
                    metadata=True,
                    logical_k=k,
                    logical_n=n,
                    experts=experts,
                    policy=policy,
                )
                plain = runtime.kernel(
                    root / (projection + "-plain") / "mxfp4_gemm.so", "mxfp4_gemm"
                )
                assert grouped.k == k and grouped.n == n
                c, s = fixture(len(ids), n, k)
                params = native_policy(k, n, policy=policy)
                ph, sh = pack_experts(
                    zip(c, s),
                    k=k,
                    n=n,
                    count=len(ids),
                    panel_k=params["PANEL_K"],
                    block_n=min(params["BN"], 128),
                )
                assert ph.shape[1] == k * n // 8 and sh.shape[1] == k * n // 32
                p = torch.empty(
                    (experts, ph.shape[1]), dtype=torch.int32, device="npu:0"
                )
                scales = torch.empty(
                    (experts, sh.shape[1]), dtype=torch.float16, device="npu:0"
                )
                for j, expert in enumerate(ids):
                    p[expert].copy_(torch.from_numpy(ph[j]))
                    scales[expert].copy_(torch.from_numpy(sh[j]))
                dense = [weight(c[j], s[j], k) for j in range(len(ids))]
                rows_cases = args.small_rows if policy == "small" else args.large_rows
                for rows in rows_cases:
                    x = (
                        torch.randn(
                            (rows * len(ids), k), dtype=torch.float16, device="npu:0"
                        )
                        * 0.125
                    )
                    meta = metadata_tensor(
                        torch, experts, ids, [rows] * len(ids), x.device
                    )
                    ys = {
                        name: x.new_empty((len(x), n)) for name in ("grouped", "plain")
                    }
                    gc = grouped.bind(x, p, scales, meta, out=ys["grouped"])
                    pc = [
                        plain.bind(
                            A=x[j * rows : (j + 1) * rows],
                            P=p[e],
                            S2=scales[e],
                            C=ys["plain"][j * rows : (j + 1) * rows],
                        )
                        for j, e in enumerate(ids)
                    ]

                    def sequential():
                        for call in pc:
                            call()

                    calls = {"grouped": gc, "plain": sequential}
                    for call in calls.values():
                        call()
                    torch.npu.synchronize()
                    torch.testing.assert_close(
                        ys["grouped"], ys["plain"], rtol=0, atol=0
                    )
                    xh, yh = x.cpu().numpy(), ys["grouped"].cpu().numpy()
                    max_error = 0.0
                    for j, w in enumerate(dense):
                        selected = (
                            np.arange(rows)
                            if rows <= 6
                            else np.unique(np.linspace(0, rows - 1, 5, dtype=int))
                        )
                        selected += j * rows
                        expected = (
                            xh[selected].astype(np.float64) @ w.astype(np.float64).T
                        ).astype(np.float16)
                        error = np.abs(
                            yh[selected].astype(np.float32)
                            - expected.astype(np.float32)
                        )
                        max_error = max(max_error, float(error.max()))
                        np.testing.assert_allclose(
                            yh[selected], expected, rtol=0.002, atol=0.002
                        )
                    checks.append(
                        dict(
                            policy=policy,
                            projection=projection,
                            rows=rows,
                            reference=True,
                            plain_exact=True,
                            max_abs_error=max_error,
                        )
                    )
                    graphs = {}
                    for name, call in calls.items():
                        graph = torch.npu.NPUGraph()
                        with torch.npu.graph(graph):
                            call()
                        graphs[name] = graph
                        for _ in range(5):
                            graph.replay()
                    torch.npu.synchronize()
                    trials = []
                    for trial in range(args.trials):
                        submissions = []
                        for repeat in range(args.repeats):
                            names = (
                                ("grouped", "plain")
                                if (trial + repeat) % 2
                                else ("plain", "grouped")
                            )
                            for name in names:
                                start, stop = (
                                    torch.npu.Event(enable_timing=True)
                                    for _ in range(2)
                                )
                                start.record()
                                graphs[name].replay()
                                stop.record()
                                submissions.append((name, start, stop))
                        torch.npu.synchronize()
                        times = {name: [] for name in graphs}
                        for name, start, stop in submissions:
                            times[name].append(start.elapsed_time(stop) * 1000)
                        trials.append(
                            {name: median(samples) for name, samples in times.items()}
                        )
                    record = dict(
                        policy=policy,
                        projection=projection,
                        rows_per_expert=rows,
                        active=len(ids),
                        grouped_us=median(t["grouped"] for t in trials),
                        plain_us=median(t["plain"] for t in trials),
                        trials=trials,
                    )
                    record["ratio"] = record["grouped_us"] / record["plain_us"]
                    cases.append(record)
                    print(json.dumps(record), flush=True)
                # One fixed-address graph supports changing expert counts and zero live rows.
                capacity = 193 if policy == "small" else 1537
                x = (
                    torch.randn((capacity, k), dtype=torch.float16, device="npu:0")
                    * 0.125
                )
                out = x.new_full((capacity, n), 123)
                meta = metadata_tensor(torch, experts, ids, [0] * len(ids), x.device)
                call = grouped.bind(x, p, scales, meta, out=out)
                call()
                torch.npu.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    call()
                pointers = [t.data_ptr() for t in (x, p, scales, out, meta)]
                for counts in ([6, 0, 33, 0, 1, 0], [0, 0, 0, 0, 0, capacity], [0] * 6):
                    meta.copy_(metadata_tensor(torch, experts, ids, counts, x.device))
                    x.normal_(0, 0.125)
                    out.fill_(123)
                    graph.replay()
                    torch.npu.synchronize()
                    yh, xh = out.cpu().numpy(), x.cpu().numpy()
                    begin = 0
                    for w, count in zip(dense, counts):
                        if count:
                            selected = np.unique(
                                np.linspace(
                                    begin, begin + count - 1, min(count, 5), dtype=int
                                )
                            )
                            expected = (
                                xh[selected].astype(np.float64) @ w.astype(np.float64).T
                            ).astype(np.float16)
                            np.testing.assert_allclose(
                                yh[selected], expected, rtol=0.002, atol=0.002
                            )
                        begin += count
                    np.testing.assert_array_equal(yh[begin:], 123)
                    assert pointers == [t.data_ptr() for t in (x, p, scales, out, meta)]
                    checks.append(
                        dict(
                            policy=policy,
                            projection=projection,
                            graph_counts=counts,
                            stable=True,
                        )
                    )
    (args.output / "result.json").write_text(
        json.dumps(dict(health=health, cases=cases, checks=checks), indent=2) + "\n"
    )
    if args.require_performance:
        assert all(t["grouped"] <= t["plain"] for c in cases for t in c["trials"]), (
            cases
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical", type=int, required=True)
    p.add_argument("--artifact", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--projections", nargs="+", default=["up", "down"], choices=["up", "down"]
    )
    p.add_argument(
        "--policies", nargs="+", default=["small", "large"], choices=["small", "large"]
    )
    p.add_argument("--small-rows", nargs="+", type=int, default=[1, 6, 33])
    p.add_argument("--large-rows", nargs="+", type=int, default=[512, 2048, 8192])
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--require-performance", action="store_true")
    run(p.parse_args())
