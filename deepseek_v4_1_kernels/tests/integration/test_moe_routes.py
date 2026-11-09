"""Native route conversion/combine, DP holes, NaN pads and replay changes."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main(args):
    from deepseek_v4_1_kernels.runtime.health import health_snapshot

    visible = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    assert visible.split(",")[args.logical] == str(args.physical)
    try:
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(args.physical)
        health_snapshot(args.physical, args.output)
    finally:
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = visible
    import torch
    import torch_npu  # noqa: F401
    from deepseek_v4_1_kernels.ops.fp8_weight import FP8Weight
    from deepseek_v4_1_kernels.ops.moe_routes import MoERoutes
    from deepseek_v4_1_kernels.ops.router import Router
    from deepseek_v4_1_kernels.tests.references.fp8_weight import reference

    torch.set_num_threads(1)
    torch.npu.set_device(args.logical)
    device = torch.device("npu", args.logical)
    router, routes = Router(device=device), MoERoutes(device=device)
    cases = []
    for rows, width in ((1, 32), (6, 288), (128, 5120), (2048, 5120)):
        x = torch.randn((rows, width), dtype=torch.bfloat16, device=device) * 0.1
        logits = torch.randn((rows, 384), device=device)
        live = torch.tensor([rows], dtype=torch.int32, device=device)
        storage = torch.empty((rows * 6, width), dtype=torch.float16, device=device)
        inverse_storage = torch.empty((rows * 6,), dtype=torch.int64, device=device)

        def invoke():
            routing = router.grouped(logits, valid_rows=live)
            sorted_x, inverse = routes.gather(
                x, routing, out=storage, inverse=inverse_storage
            )
            assert sorted_x.data_ptr() == storage.data_ptr()
            assert inverse.data_ptr() == inverse_storage.data_ptr()
            out = routes.combine(sorted_x, inverse, routing)
            return out, routing, sorted_x

        out, routing, gathered = invoke()
        torch.testing.assert_close(
            out.cpu(),
            (x.cpu().float() * routing.weights.cpu().sum(1)[:, None]).bfloat16(),
            rtol=0.008,
            atol=0.001,
        )
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            out, routing, gathered = invoke()
        for valid in (rows, rows // 2, 0):
            live.fill_(valid)
            x[valid:].fill_(float("nan"))
            graph.replay()
            expected = torch.zeros_like(x, device="cpu")
            expected[:valid] = (x[:valid].cpu().float() * 1.5).bfloat16()
            torch.testing.assert_close(out.cpu(), expected, rtol=0.008, atol=0.001)
            assert torch.isfinite(out).all().item()
            assert routing.metadata.cpu()[1].item() == valid * 6
        cases.append(dict(rows=rows, hidden=width, graph=True))
        del graph

    rows, stride = 24, 3
    x = torch.randn((rows, 5120), dtype=torch.bfloat16, device=device) * 0.1
    logits = torch.randn((rows, 384), device=device)
    counts = torch.tensor([0, 1, 2, 3, 1, 0, 3, 2], dtype=torch.int64, device=device)

    def invoke_dp():
        routing = router.grouped(logits, dp_counts=counts, dp_stride=stride)
        gathered, inverse = routes.gather(x, routing)
        return routes.combine(gathered, inverse, routing), routing

    invoke_dp()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out, routing = invoke_dp()
    for host_counts in ([0, 1, 2, 3, 1, 0, 3, 2], [3, 0, 1, 0, 2, 3, 0, 1], [0] * 8):
        counts.copy_(torch.tensor(host_counts, dtype=torch.int64))
        valid = torch.arange(rows) % stride < torch.tensor(
            host_counts
        ).repeat_interleave(stride)
        host_x = torch.randn((rows, 5120), dtype=torch.bfloat16) * 0.1
        host_x[~valid] = float("nan")
        x.copy_(host_x)
        host_logits = torch.randn((rows, 384))
        host_logits[~valid] = float("nan")
        logits.copy_(host_logits)
        graph.replay()
        expected = torch.zeros_like(host_x)
        expected[valid] = (host_x[valid].float() * 1.5).bfloat16()
        torch.testing.assert_close(out.cpu(), expected, rtol=0.008, atol=0.001)
        assert (routing.ids.cpu()[~valid] == -1).all()
        assert (routing.weights.cpu()[~valid] == 0).all()
        assert routing.metadata.cpu()[1].item() == sum(host_counts) * 6
    del graph
    # Dense conversion must follow the selected logical device, including LUTs.
    codes = torch.randint(0, 120, (65, 129), dtype=torch.uint8)
    scales = torch.full((3, 5), 127, dtype=torch.uint8)
    decoder = FP8Weight(device=device)
    decoded = decoder.load_cpu(codes, scales, chunk_rows=32)
    assert decoded.device == device
    torch.testing.assert_close(decoded.cpu(), reference(codes, scales), rtol=0, atol=0)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "result.json").write_text(
        json.dumps(
            dict(
                status="passed",
                device=str(device),
                cases=cases,
                dp_graph=True,
                fp8_load=True,
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        "PASS: BF16/FP16 routes, FP32 UB combine, DP holes/NaN pads, Graph replay and FP8 device selection",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical", type=int, required=True)
    p.add_argument("--logical", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
