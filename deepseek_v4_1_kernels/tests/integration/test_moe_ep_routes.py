"""EP shard coverage, DP holes and changing routes under NPU Graph replay."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def run(args):
    assert os.environ["ASCEND_RT_VISIBLE_DEVICES"] == str(args.physical)
    from deepseek_v4_1_kernels.runtime.health import health_snapshot

    args.output.mkdir(parents=True, exist_ok=False)
    health = health_snapshot(args.physical, args.output)
    import torch
    import torch_npu  # noqa: F401
    from deepseek_v4_1_kernels.ops.moe_routes import MoERoutes
    from deepseek_v4_1_kernels.ops.router import Router

    torch.npu.set_device(0)
    torch.manual_seed(731)
    router, routes = Router(), MoERoutes()
    records = []
    for rows in (1, 6, 64, 1024):
        logits = torch.randn((rows, 384), device="npu:0")
        valid_rows = torch.tensor([rows], dtype=torch.int32, device="npu:0")
        x = torch.randn((rows, args.hidden), dtype=torch.bfloat16, device="npu:0") * 0.1
        for ep in (2, 4, 8):

            def invoke():
                global_plan = router.route(logits, valid_rows=valid_rows)
                plans, outputs = [], []
                for rank in range(ep):
                    plan = router.bucket(global_plan.ids, global_plan.weights, rank * (384 // ep), 384 // ep)
                    gathered, inverse = routes.gather(x, plan)
                    outputs.append(routes.combine(gathered, inverse, plan))
                    plans.append(plan)
                return global_plan, plans, outputs

            invoke()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                global_plan, plans, outputs = invoke()
            pointers = [v.data_ptr() for p in plans for v in p]
            for mode in ("uniform", "hot", "last", "empty"):
                if mode in ("hot", "last"):
                    host = torch.full((rows, 384), -20.0)
                    start = 0 if mode == "hot" else 378
                    host[:, start : start + 6] = torch.arange(6).float() / 4 + 2
                    logits.copy_(host)
                else:
                    logits.normal_()
                valid = (
                    rows // 2 if mode == "last" else (0 if mode == "empty" else rows)
                )
                valid_rows.fill_(valid)
                x.normal_(0, 0.1)
                x[valid:].fill_(float("nan"))
                graph.replay()
                torch.npu.synchronize()
                ids = global_plan.ids.cpu()
                offsets = global_plan.offsets.cpu()
                original_order = global_plan.order.cpu()
                coverage = torch.zeros_like(ids, dtype=torch.int64)
                summed = torch.zeros((rows, args.hidden))
                for rank, (plan, output) in enumerate(zip(plans, outputs)):
                    lo, hi = rank * (384 // ep), (rank + 1) * (384 // ep)
                    owned = (ids >= lo) & (ids < hi)
                    expected_ids = torch.where(owned, ids - lo, -1)
                    torch.testing.assert_close(
                        plan.ids.cpu(), expected_ids, rtol=0, atol=0
                    )
                    coverage += (plan.ids.cpu() >= 0).long()
                    torch.testing.assert_close(
                        plan.weights.cpu(), global_plan.weights.cpu(), rtol=0, atol=0
                    )
                    local_counts = global_plan.counts.cpu()[lo:hi]
                    torch.testing.assert_close(
                        plan.counts.cpu(), local_counts, rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        plan.offsets.cpu(),
                        offsets[lo : hi + 1] - offsets[lo],
                        rtol=0,
                        atol=0,
                    )
                    total = int(local_counts.sum())
                    meta = plan.metadata.cpu()
                    assert meta[:4].tolist() == [
                        int((local_counts > 0).sum()),
                        total,
                        0,
                        1,
                    ]
                    expected_meta, begin = [], 0
                    for expert, count in enumerate(local_counts.tolist()):
                        if count:
                            expected_meta += [expert, begin, count, 0]
                        begin += count
                    assert meta[4 : 4 + len(expected_meta)].tolist() == expected_meta
                    torch.testing.assert_close(
                        plan.order.cpu()[:total],
                        original_order[int(offsets[lo]) : int(offsets[hi])],
                        rtol=0,
                        atol=0,
                    )
                    # Exact eager capacity must retain inverse entries indexed
                    # by the original global slots, including the final token.
                    guard = 64
                    compact_storage = x.new_full(
                        (total * args.hidden + 2 * guard,), 123, dtype=torch.float16
                    )
                    compact = compact_storage[guard:-guard].view(total, args.hidden)
                    inverse_storage = torch.full(
                        (rows * 6 + 2 * guard,),
                        -999,
                        dtype=torch.int32,
                        device=x.device,
                    )
                    inverse = inverse_storage[guard:-guard]
                    routes.gather(x, plan, out=compact, inverse=inverse)
                    compact_output = routes.combine(compact, inverse, plan)
                    torch.testing.assert_close(compact_output, output, rtol=0, atol=0)
                    order = plan.order.cpu()[:total]
                    expected_rows = x.cpu()[order // 6].float().half()
                    torch.testing.assert_close(
                        compact.cpu(), expected_rows, rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        inverse.cpu()[order], torch.arange(total), rtol=0, atol=0
                    )
                    assert bool((compact_storage[:guard] == 123).all())
                    assert bool((compact_storage[-guard:] == 123).all())
                    assert bool((inverse_storage[:guard] == -999).all())
                    assert bool((inverse_storage[-guard:] == -999).all())
                    assert torch.isfinite(output).all()
                    summed += output.cpu().float()
                torch.testing.assert_close(coverage, (ids >= 0).long(), rtol=0, atol=0)
                expected = torch.zeros_like(summed)
                expected[:valid] = (
                    x[:valid].cpu().float()
                    * global_plan.weights.cpu()[:valid].sum(1)[:, None]
                )
                torch.testing.assert_close(summed, expected, rtol=0.008, atol=0.003)
                assert pointers == [v.data_ptr() for p in plans for v in p]
                records.append(dict(rows=rows, ep=ep, mode=mode, compact_canary=True))
            del graph
    (args.output / "result.json").write_text(
        json.dumps(dict(status="passed", health=health, cases=records), indent=2) + "\n"
    )
    print(f"PASS: {len(records)} EP partition/recombine Graph cases", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
