"""Router -> gather -> quantized GMM/SwiGLU/GMM -> BF16 combine.

Both weight formats use independent decoded weights and FP64 dot products.
Graph replay changes the source, routing and live row count in place.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def run(args):
    from deepseek_v4_1_kernels.runtime.health import health_snapshot

    args.output.mkdir(parents=True, exist_ok=False)
    health = health_snapshot(args.physical, args.output)
    import torch
    import torch_npu  # noqa: F401
    from deepseek_v4_1_kernels.tests.support.quant_weights import matched_weights
    from deepseek_v4_1_kernels.ops.elementwise import PackedClippedSwiGLU
    from deepseek_v4_1_kernels.ops.moe_routes import MoERoutes
    from deepseek_v4_1_kernels.ops.quant_grouped_gemm import NativeGroupedGemm, geometry
    from deepseek_v4_1_kernels.ops.router import Router
    from deepseek_v4_1_kernels.paths import native_library_path
    from deepseek_v4_1_kernels.runtime.native import load_library

    torch.set_num_threads(1)
    torch.npu.set_device(0)
    load_library(args.library_dir / "libdsv41_kernels.so")
    torch.manual_seed(71109)
    router, routes = Router(), MoERoutes()
    rng, records = np.random.default_rng(71109), []

    def weights(k, n, experts, fmt, bm, reverse=False):
        layout = geometry(k, n, block_m=bm)
        packed, scales, decoded = matched_weights(
            n, k, layout["PANEL_K"], layout["PACK_N"]
        )
        # Distinct experts expose accidental expert/offset reuse. Powers of
        # two preserve exact FP16 dequantization and compact scale encoding.
        factors = np.exp2(-(np.arange(experts) % 3)).astype(np.float16)
        if reverse:
            factors = factors[::-1].copy()
        host_scales = scales[None, :] * factors[:, None]
        if fmt == "mxfp4":
            tagged = np.where(
                host_scales < 2**-14,
                -host_scales.astype(np.float64) * 1024,
                host_scales,
            ).astype(np.float16)
            host_scales = (tagged.view(np.uint16) >> 8).astype(np.uint8)
            host_scales = (
                host_scales.reshape(experts, -1, 2, 16)
                .transpose(0, 1, 3, 2)
                .reshape(experts, -1)
                .copy()
            )
        device_packed = torch.from_numpy(packed).npu().expand(experts, -1).contiguous()
        device_scales = torch.from_numpy(host_scales).npu()
        oracle = decoded[fmt][None, :, :] * factors[:, None, None]
        return device_packed, device_scales, oracle

    for rows, hidden, intermediate, experts, topk in (
        (1, 128, 96, 64, 2),
        (6, 256, 128, 192, 5),
        (33, 128, 96, 64, 2),
        (257, 256, 128, 192, 5),
    ):
        capacity = rows * topk
        bm = 128 if rows >= 128 else 16
        for fmt in ("int4", "mxfp4"):
            up = NativeGroupedGemm(
                hidden, 2 * intermediate, experts=experts, weight_format=fmt, block_m=bm
            )
            down = NativeGroupedGemm(
                intermediate, hidden, experts=experts, weight_format=fmt, block_m=bm
            )
            pu, su, wu = weights(hidden, 2 * intermediate, experts, fmt, bm)
            pd, sd, wd = weights(intermediate, hidden, experts, fmt, bm, reverse=True)
            x = torch.empty((rows, hidden), dtype=torch.bfloat16, device="npu")
            logits = torch.empty((rows, experts), device="npu")
            live = torch.full((1,), rows, dtype=torch.int32, device="npu")
            workspace = router.workspace(logits, topk=topk)
            routing = router.grouped(
                logits.zero_(), topk=topk, valid_rows=live, workspace=workspace
            )
            outputs = dict(
                ids_out=routing.ids,
                weights_out=routing.weights,
                counts_out=routing.counts,
                offsets_out=routing.offsets,
                order_out=routing.order,
                metadata_out=routing.metadata,
            )
            gathered = x.new_empty((capacity, hidden), dtype=torch.float16)
            inverse = routing.order.new_empty(capacity)
            gate_up = gathered.new_empty((capacity, 2 * intermediate))
            activated = gathered.new_empty((capacity, intermediate))
            values = torch.empty_like(gathered)
            output = torch.empty_like(x)
            stream = torch.npu.Stream()
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                up_call = up.bind(gathered, pu, su, routing.metadata, out=gate_up)
                activation = PackedClippedSwiGLU(
                    dimension=intermediate, dtype="f16", prefix=True
                ).bind(gate_up, out=activated, rows=routing.metadata[1:2])
                down_call = down.bind(activated, pd, sd, routing.metadata, out=values)

            def invoke():
                router.grouped(
                    logits, topk=topk, valid_rows=live, workspace=workspace, **outputs
                )
                routes.gather(x, routing, out=gathered, inverse=inverse)
                up_call()
                activation()
                down_call()
                routes.combine(values, inverse, routing, out=output)

            pointers = [
                t.data_ptr()
                for t in (
                    x,
                    logits,
                    live,
                    *routing,
                    gathered,
                    inverse,
                    gate_up,
                    activated,
                    values,
                    output,
                )
            ]
            graph = None
            for generation, valid in enumerate((rows, rows // 2, 0, rows)):
                source = torch.from_numpy(
                    (rng.standard_normal((rows, hidden)) * 0.125).astype(np.float32)
                ).bfloat16()
                scores = torch.from_numpy(
                    rng.standard_normal((rows, experts)).astype(np.float32)
                )
                if generation == 3:
                    scores.fill_(-20)
                    scores[:, -topk:] = torch.arange(topk).float() + 2
                source[valid:] = float("nan")
                with torch.npu.stream(stream):
                    x.copy_(source)
                    logits.copy_(scores)
                    live.fill_(valid)
                for mode in ("eager", "graph"):
                    with torch.npu.stream(stream):
                        for tensor in (gate_up, activated, values, output):
                            tensor.fill_(float("nan"))
                        if mode == "eager":
                            invoke()
                        else:
                            if graph is None:
                                graph = torch.npu.NPUGraph()
                                with torch.npu.graph(graph, stream=stream):
                                    invoke()
                            graph.replay()
                    stream.synchronize()
                    ids, probabilities = routing.ids.cpu(), routing.weights.cpu()
                    expected_ids = (
                        scores[:valid]
                        .argsort(dim=1, descending=True, stable=True)[:, :topk]
                        .int()
                    )
                    torch.testing.assert_close(ids[:valid], expected_ids)
                    assert bool((ids[valid:] == -1).all())
                    selected = torch.nn.functional.softplus(
                        scores[:valid].double()
                    ).sqrt()
                    selected = selected.gather(1, expected_ids.long())
                    expected_probability = (
                        selected / (selected.sum(1, keepdim=True) + 1e-20) * 1.5
                    )
                    torch.testing.assert_close(
                        probabilities[:valid],
                        expected_probability.float(),
                        rtol=2e-5,
                        atol=2e-6,
                    )
                    assert bool((probabilities[valid:] == 0).all())
                    expected = torch.zeros(rows, hidden)
                    source_half = source.float().half().numpy()
                    for token in range(valid):
                        for slot, expert in enumerate(expected_ids[token].tolist()):
                            gu = (
                                source_half[token].astype(np.float64)
                                @ wu[expert].astype(np.float64).T
                            ).astype(np.float16)
                            gate, value = np.split(gu.astype(np.float32), 2)
                            act = (
                                (
                                    torch.nn.functional.silu(
                                        torch.from_numpy(gate).clamp(max=10)
                                    )
                                    * torch.from_numpy(value).clamp(-10, 10)
                                )
                                .half()
                                .numpy()
                            )
                            partial = (
                                act.astype(np.float64) @ wd[expert].astype(np.float64).T
                            ).astype(np.float16)
                            expected[token] += (
                                torch.from_numpy(partial).float()
                                * probabilities[token, slot]
                            )
                    torch.testing.assert_close(
                        output.cpu().float(),
                        expected.bfloat16().float(),
                        rtol=0.008,
                        atol=0.004,
                    )
                    assert bool(torch.isfinite(output).all())
                    assert bool(torch.isnan(values[valid * topk :]).all())
                    assert pointers == [
                        t.data_ptr()
                        for t in (
                            x,
                            logits,
                            live,
                            *routing,
                            gathered,
                            inverse,
                            gate_up,
                            activated,
                            values,
                            output,
                        )
                    ]
                    records.append(
                        dict(
                            rows=rows,
                            hidden=hidden,
                            intermediate=intermediate,
                            experts=experts,
                            topk=topk,
                            format=fmt,
                            generation=generation,
                            valid=valid,
                            mode=mode,
                        )
                    )
            del graph
            print(
                f"PASS {fmt} M={rows} H={hidden} I={intermediate} E={experts}",
                flush=True,
            )
    library = native_library_path()
    report = dict(
        status="passed",
        health=health,
        library=str(library),
        library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
        checks=len(records),
        records=records,
    )
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument("--library-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
