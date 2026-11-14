"""Eight-NPU checkpoint TP shards, native routes/local MoE, HCCL and Graph.

Loads six real experts across layer 0's global range; all other experts are deliberately
unloaded and never routed. This is a layer test, not full-model qualification.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def worker(rank, output, checkpoint, ep):
    from types import SimpleNamespace

    import numpy as np
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401
    from deepseek_v4_1_kernels.ops import MXFP4LocalExperts, NativeGroupedGemm, Router
    from deepseek_v4_1_kernels.tests.references.mxfp4_grouped import (
        checkpoint as read,
    )
    from deepseek_v4_1_kernels.tests.references.mxfp4_grouped import (
        weight,
    )
    from moe_ascend_npu.patches.dsv41_npu_moe import (
        ResidentMXFP4Method,
        expert_scratch,
        projections,
    )
    from moe_ascend_npu.patches.dsv41_npu_moe import (
        activation as activation_op,
    )

    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    dist.init_process_group(
        "hccl", init_method=f"file://{output}/hccl-init", rank=rank, world_size=8
    )
    layer = torch.nn.Module()
    tp = 8 // ep
    tp_rank, ep_rank = rank % tp, rank // tp
    layer.moe_ep_size, layer.moe_tp_size, layer.moe_tp_rank = ep, tp, tp_rank
    layer._expert_storage_rank, layer._num_global_routed = ep_rank, 384
    layer.moe_ep_rank = ep_rank
    width, experts = 2304 // tp, 384 // ep
    layer.num_fused_shared_experts, layer.layer_id = 0, 0
    method = ResidentMXFP4Method()
    method.create_weights(
        layer, experts, 5120, width, torch.bfloat16, moe_intermediate_size=2304
    )
    assert layer.gate_up_scales.dtype == layer.down_scales.dtype == torch.uint8
    method.create_moe_runner(
        layer,
        SimpleNamespace(
            is_gated=True,
            activation="silu",
            apply_router_weight_on_input=False,
            swiglu_limit=10,
        ),
    )
    selected_experts = [0, 64, 128, 192, 256, 383]
    full13, fulls13 = read(checkpoint, selected_experts, "gate_up")
    full2, fulls2 = read(checkpoint, selected_experts, "down")
    reference13, reference2 = [], []
    for expert in range(6):
        for shard, codes, scales in (
            ("w1", full13[expert][:2304], fulls13[expert][:2304]),
            ("w3", full13[expert][2304:], fulls13[expert][2304:]),
            ("w2", full2[expert], fulls2[expert]),
        ):
            for suffix, raw in (("weight", codes), ("weight_scale_inv", scales)):
                name = ("w2_" if shard == "w2" else "w13_") + suffix
                method.weight_loader(
                    getattr(layer, name),
                    torch.from_numpy(np.array(raw)),
                    name,
                    shard,
                    selected_experts[expert],
                )
        lo, hi = tp_rank * width, (tp_rank + 1) * width
        reference13.append(
            weight(
                np.concatenate(
                    (full13[expert][lo:hi], full13[expert][2304 + lo : 2304 + hi])
                ),
                np.concatenate(
                    (fulls13[expert][lo:hi], fulls13[expert][2304 + lo : 2304 + hi])
                ),
                5120,
            )
        )
        reference2.append(
            weight(
                full2[expert][:, lo // 2 : hi // 2],
                fulls2[expert][:, lo // 32 : hi // 32],
                width,
            )
        )
    up, down = projections(experts, 5120, width, "small")
    assert isinstance(up, NativeGroupedGemm) and isinstance(down, NativeGroupedGemm)
    method.local_experts = MXFP4LocalExperts(
        up,
        down,
        (layer.gate_up_packed, layer.gate_up_scales),
        (layer.down_packed, layer.down_scales),
        limit=10,
        activation_op=activation_op(width),
    )
    # Values and routing are identical on every TP rank, as after attention DP gather.
    generator = torch.Generator().manual_seed(81)
    local = (
        (torch.randn((6, 5120), generator=generator) * 0.125 + rank * 0.001)
        .bfloat16()
        .to(device)
    )
    gathered = torch.empty((48, 5120), dtype=torch.bfloat16, device=device)
    dist.all_gather_into_tensor(gathered, local)
    logits = torch.zeros((48, 384), device=device)
    bias = torch.full((384,), -100.0, device=device)
    bias[selected_experts] = torch.arange(6, dtype=torch.float32, device=device)
    counts = torch.full((8,), 6, dtype=torch.int64, device=device)
    router = Router(device=device)

    def run(scatter=False):
        routing = router(logits, bias, dp_counts=counts, dp_stride=6)
        local_plan = router.bucket(*routing, method.first_expert, method.e)
        value = method.routed(gathered, local_plan)
        if scatter:
            local_value = torch.empty_like(local)
            dist.reduce_scatter_tensor(local_value, value)
            value = local_value
        else:
            dist.all_reduce(value)
        return value, routing

    result, routing = run()
    scattered, _ = run(scatter=True)
    torch.testing.assert_close(
        scattered, result[rank * 6 : (rank + 1) * 6], rtol=0.025, atol=0.02
    )
    host_x = gathered.cpu().float().numpy().astype(np.float16)
    expected_local = torch.zeros((48, 5120), dtype=torch.float32)
    ids, coefficients = routing[0].cpu().long(), routing[1].cpu()
    for expert in range(6):
        global_id = selected_experts[expert]
        if not method.first_expert <= global_id < method.first_expert + experts:
            continue
        gu = (
            host_x.astype(np.float64) @ reference13[expert].astype(np.float64).T
        ).astype(np.float16)
        g, u = torch.from_numpy(gu).float().chunk(2, -1)
        activation = (
            (torch.nn.functional.silu(g.clamp(max=10)) * u.clamp(-10, 10))
            .half()
            .numpy()
        )
        y = (
            activation.astype(np.float64) @ reference2[expert].astype(np.float64).T
        ).astype(np.float16)
        coefficient = ((ids == global_id) * coefficients).sum(1)
        expected_local.add_(torch.from_numpy(y).float() * coefficient[:, None])
    expected = expected_local.bfloat16().to(device)
    dist.all_reduce(expected)
    torch.testing.assert_close(result.cpu(), expected.cpu(), rtol=0.025, atol=0.02)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        run()
        run(scatter=True)
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        captured, captured_routing = run()
        captured_scattered, _ = run(scatter=True)
    arena = expert_scratch(device, stream.npu_stream, 5120, width)
    old_storage = arena.buffers[0].data_ptr()
    # An eager prefill may outgrow decode's arena. Only captured generations
    # must persist; a later eager growth must not retain another large arena.
    arena.get(4096)
    assert arena.retired[-1][0].data_ptr() == old_storage
    retired = len(arena.retired)
    arena.get(8192)
    assert len(arena.retired) == retired
    # Returning to a small request must reclaim eager high-water storage while
    # the graph continues using its original captured generation.
    arena.get(512)
    assert arena.capacity == 512
    assert len(arena.retired) == retired
    for host_counts in ([6] * 8, [0, 1, 2, 3, 4, 5, 6, 0]):
        counts.copy_(torch.tensor(host_counts, dtype=torch.int64))
        graph.replay()
        valid = torch.arange(48) % 6 < torch.tensor(host_counts).repeat_interleave(6)
        ref = expected.cpu()
        ref[~valid] = 0
        torch.testing.assert_close(captured.cpu(), ref, rtol=0.025, atol=0.02)
        torch.testing.assert_close(
            captured_scattered.cpu(),
            ref[rank * 6 : (rank + 1) * 6],
            rtol=0.025,
            atol=0.02,
        )
        assert (captured_routing[0].cpu() >= 0).sum().item() == sum(host_counts) * 6
    # Repeated real input has the same independent checkpoint oracle on every
    # row. Exercise both projections through the actual resident entry at decode,
    # medium and prefill sizes, without materializing a large FP64 reference.
    counts.fill_(6)
    prefill_geometries = []
    oracle = expected[:1]
    for tokens in (6, 2048, 8192, 16384, 32768):
        repeated = gathered[:1].expand(tokens, -1).contiguous()
        scores = torch.zeros((tokens, 384), device=device)
        plan = router(scores, bias)
        local_plan = router.bucket(*plan, method.first_expert, method.e)
        value = method.routed(repeated, local_plan, compact=True)
        dist.all_reduce(value)
        torch.testing.assert_close(
            value, oracle.expand_as(value), rtol=0.025, atol=0.02
        )
        current = expert_scratch(
            device, torch.npu.current_stream(device).npu_stream, 5120, width
        )
        local_rows = int(
            ((plan[0] >= method.first_expert) & (plan[0] < method.first_expert + experts))
            .sum().item()
        )
        if ep > 1:
            assert current.capacity >= local_rows
            assert current.slot_capacity >= tokens * 6
        binding = current.bindings.get(method.local_experts)
        prefill_geometries.append(
            dict(
                tokens=tokens,
                local_rows=local_rows,
                activation_capacity=current.capacity,
                inverse_capacity=current.slot_capacity,
                block_m=[op.block_m for op in binding[1].projections]
                if binding and local_rows
                else [],
            )
        )
    (output / f"rank-{rank}.json").write_text(
        json.dumps(
            dict(
                rank=rank,
                device=str(device),
                checkpoint_experts=6,
                native_hidden=5120,
                native_width=width,
                moe_ep=ep,
                moe_tp=tp,
                hccl=True,
                graph=True,
                reduce_scatter=True,
                scratch_growth_preserves_graph=True,
                scratch_shrink_preserves_graph=True,
                backend="ascendc",
                decode_prefill=prefill_geometries,
            )
        )
        + "\n"
    )
    del graph
    dist.destroy_process_group()


def main(args):
    from deepseek_v4_1_kernels.runtime.health import health_snapshot

    physical = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    assert len(physical.split(",")) == 8
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        for p in physical.split(","):
            os.environ["ASCEND_RT_VISIBLE_DEVICES"] = p
            health_snapshot(int(p), args.output / f"health-{p}")
    finally:
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = physical
    import torch.multiprocessing as mp

    mp.spawn(
        worker,
        args=(args.output.resolve(), args.checkpoint, args.ep),
        nprocs=8,
        join=True,
    )
    (args.output / "result.json").write_text(
        json.dumps(
            dict(
                status="passed",
                ranks=8,
                scope="six checkpoint experts across the global range, TP/EP, HCCL and dynamic DP Graph",
                moe_ep=args.ep,
                moe_tp=8 // args.ep,
            )
        )
        + "\n"
    )
    print(
        "PASS: eight-card resident checkpoint shards, native routes/MoE, HCCL and Graph",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ep", type=int, choices=(1, 2, 4, 8), default=1)
    p.add_argument("--checkpoint", default="/mnt/models/DeepSeek-V4.1-Flash-1017")
    main(p.parse_args())
