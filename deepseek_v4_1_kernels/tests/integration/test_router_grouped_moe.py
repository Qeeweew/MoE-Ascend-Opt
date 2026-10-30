"""Router metadata -> FP16 GMM/SwiGLU/GMM with a BF16 SGLang boundary."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import numpy as np


def run(args):
    from ascendflow.device import health_snapshot

    args.output.mkdir(parents=True, exist_ok=False)
    health = health_snapshot(args.physical, args.output)
    import torch
    import torch_npu  # noqa: F401
    from ascendflow import TorchRuntime
    from deepseek_v4_1_kernels.builders.mxfp4_grouped import pack_experts, shard_expert
    from deepseek_v4_1_kernels.ops.mxfp4_grouped_gemm import (
        MXFP4GroupedGemm,
        MXFP4LocalExperts,
    )
    from deepseek_v4_1_kernels.ops.router import Router
    from deepseek_v4_1_kernels.tests.references.mxfp4_grouped import fixture, weight
    from moe_ascend_npu.patches.mxfp4_grouped_method import AscendFlowMXFP4RunnerCore

    importlib.import_module("sglang.srt.layers.quantization.base_config")
    from sglang.srt.layers.moe.moe_runner.ascend import AscendRunnerInput

    torch.npu.set_device(0)
    torch.set_num_threads(1)
    rng = np.random.default_rng(493)
    router = Router(library_dir=args.library_dir)
    records = []

    def reference(x, ids, a, b):
        flat = ids.cpu().numpy().ravel()
        order = np.argsort(flat, kind="stable")
        order = order[flat[order] >= 0]
        expected = np.zeros((flat.size, 128), dtype=np.float16)
        for e in np.unique(flat[flat >= 0]):
            where = np.flatnonzero(flat[order] == e)
            gu = (
                x[order[where] // ids.shape[1]].astype(np.float64)
                @ a[e].astype(np.float64).T
            ).astype(np.float16)
            g, u = np.split(gu.astype(np.float32), 2, axis=1)
            value = (
                (
                    torch.nn.functional.silu(torch.from_numpy(g).clamp(max=10))
                    * torch.from_numpy(u).clamp(-10, 10)
                )
                .numpy()
                .astype(np.float16)
            )
            expected[where] = (
                value.astype(np.float64) @ b[e].astype(np.float64).T
            ).astype(np.float16)
        return torch.from_numpy(expected).to(torch.bfloat16)

    with TorchRuntime() as runtime:
        for e in (128, 384):
            c13, s13 = fixture(e, 512, 128)
            c2, s2 = fixture(e, 128, 256, seed=182)
            rows, k = 6, (3 if e == 128 else 6)
            source = (rng.standard_normal((rows, 128)) * 0.125).astype(np.float16)
            source = (
                torch.from_numpy(source)
                .to(torch.bfloat16)
                .float()
                .numpy()
                .astype(np.float16)
            )
            x = torch.from_numpy(source).to(torch.bfloat16).npu()
            logits = torch.randn((rows, e), device="npu:0")
            bias = torch.randn(e, device="npu:0") * 0.1
            live = torch.tensor([rows], dtype=torch.int32, device="npu:0")
            kw = dict(
                ids_out=torch.empty((rows, k), dtype=torch.int32, device="npu:0"),
                weights_out=torch.empty((rows, k), device="npu:0"),
                counts_out=torch.empty(e, dtype=torch.int32, device="npu:0"),
                offsets_out=torch.empty(e + 1, dtype=torch.int64, device="npu:0"),
                order_out=torch.empty(rows * k, dtype=torch.int64, device="npu:0"),
                metadata_out=torch.empty(
                    4 * (e + 1), dtype=torch.int64, device="npu:0"
                ),
                workspace=router.workspace(logits),
            )
            for tp in (1, 2, 4, 8) if e == 128 else (1,):
                for rank in range(tp):
                    width = 256 // tp
                    parts = [
                        shard_expert(
                            c13[j], s13[j], c2[j], s2[j], tp_rank=rank, tp_size=tp
                        )
                        for j in range(e)
                    ]
                    ap, bp = zip(*parts)
                    up = MXFP4GroupedGemm(
                        runtime,
                        logical_k=128,
                        logical_n=2 * width,
                        metadata=True,
                        experts=e,
                    )
                    down = MXFP4GroupedGemm(
                        runtime,
                        logical_k=width,
                        logical_n=128,
                        metadata=True,
                        experts=e,
                    )
                    pa, sa = pack_experts(
                        ap, n=2 * width, k=128, count=e, storage_n=up.n
                    )
                    pb, sb = pack_experts(bp, n=128, k=width, count=e, storage_n=down.n)
                    local = MXFP4LocalExperts(
                        up,
                        down,
                        (torch.from_numpy(pa).npu(), torch.from_numpy(sa).npu()),
                        (torch.from_numpy(pb).npu(), torch.from_numpy(sb).npu()),
                    )
                    core = AscendFlowMXFP4RunnerCore(local)
                    wha = [weight(*pair, 128) for pair in ap]
                    whb = [weight(*pair, width) for pair in bp]

                    def invoke():
                        routing = router.grouped(logits, bias, valid_rows=live, **kw)
                        indices = (routing.order // k).clamp(0, rows - 1)
                        sorted_x = x.index_select(0, indices)
                        inp = AscendRunnerInput(
                            hidden_states=sorted_x,
                            hidden_states_scale=None,
                            expert_tokens=routing.counts,
                            group_list_type=1,
                        )
                        return core.run(inp, metadata=routing.metadata).hidden_states

                    actual = invoke()
                    expected = reference(source, kw["ids_out"], wha, whb)
                    torch.testing.assert_close(
                        actual.cpu(), expected, rtol=0.008, atol=0.004
                    )
                    assert actual.dtype == torch.bfloat16
                    if e == 384 and tp == 1:
                        from collections import Counter

                        from torch_npu.profiler import (
                            ProfilerActivity,
                            profile,
                            tensorboard_trace_handler,
                        )

                        trace_dir = args.output / "metadata-consumer"
                        with profile(
                            activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
                            on_trace_ready=tensorboard_trace_handler(str(trace_dir)),
                        ):
                            invoke()
                            torch.npu.synchronize()
                        trace = json.loads(
                            next(trace_dir.rglob("trace_view.json")).read_text()
                        )
                        calls = Counter(
                            event.get("name")
                            for event in trace
                            if event.get("ph") == "X"
                        )
                        assert calls["dsv41::mxfp4_metadata"] == 0, calls
                        import csv

                        details = next(trace_dir.rglob("kernel_details.csv"))
                        with details.open() as stream:
                            kernels = Counter(
                                row["Name"] for row in csv.DictReader(stream)
                            )
                        assert (
                            sum(
                                v
                                for k, v in kernels.items()
                                if "mxfp4_grouped_gemm" in k
                            )
                            == 2
                        ), kernels
                        assert (
                            sum(v for k, v in kernels.items() if "mxfp4_swiglu" in k)
                            == 1
                        ), kernels
                        assert calls["aten::_to_copy"] == 2, calls
                    records.append(
                        {"experts": e, "tp": tp, "rank": rank, "mode": "eager"}
                    )
                    if rank == 0:
                        stream = torch.npu.Stream()
                        stream.wait_stream(torch.npu.current_stream())
                        with torch.npu.stream(stream):
                            invoke()
                            stream.synchronize()
                            graph = torch.npu.NPUGraph()
                            with torch.npu.graph(graph, stream=stream):
                                actual = invoke()
                            for count in (rows, 1, 0, rows - 1):
                                logits.normal_()
                                bias.normal_(0, 0.1)
                                live.fill_(count)
                                graph.replay()
                                stream.synchronize()
                                expected = reference(source, kw["ids_out"], wha, whb)
                                valid_rows = count * k
                                torch.testing.assert_close(
                                    actual[:valid_rows].cpu(),
                                    expected[:valid_rows],
                                    rtol=0.008,
                                    atol=0.004,
                                )
                                records.append(
                                    {
                                        "experts": e,
                                        "tp": tp,
                                        "rank": rank,
                                        "mode": "graph",
                                        "live": count,
                                    }
                                )
                        live.fill_(rows)
    (args.output / "result.json").write_text(
        json.dumps(
            {
                "status": "passed",
                "health": health,
                "scope": "single-NPU TP shard simulation; router metadata has local routed rows, no EP all-to-all",
                "cases": records,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"PASS: {len(records)} router/GMM/fused-activation/SGLang cases", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", required=True, type=int)
    parser.add_argument("--library-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())
