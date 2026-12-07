"""G32 CPU export, batched resident/super-slot INT8 execution, and Graph coexistence."""
import argparse
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu
import nanovllm_ext

from cpu_moe.tests.test_quarot_moe import checkpoint, decode, fixtures, reference
from moe_ascend_npu.offload.bridge import CPUBridge
from moe_ascend_npu.offload.expert_cache import UnifiedCacheConfig, UnifiedG32ExpertPool
from moe_ascend_npu.offload.prefill import StreamedMoE
from moe_ascend_npu.offload.quarot_prefill import swiglu_h32_activation
from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.int4_g32_a8 import pack_g32


def check_int8_gemm(runner, expert, rows=33):
    # Unpacked INT8 is an independent device oracle, only in this test.
    from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.h32_quant import h32_quant
    from sglang.srt.hardware_backend.npu.utils import npu_format_cast

    (gate, sg), (up, su), (down, sd) = expert

    def quant_mm(codes, scale, weight, unit):
        w8 = npu_format_cast(weight.to(torch.int8).npu().T.contiguous())
        return torch.ops.npu.npu_quant_matmul(
            codes, w8, unit.npu(), pertoken_scale=scale, output_dtype=torch.bfloat16
        )

    x = torch.randn(rows, gate.shape[1], generator=torch.Generator().manual_seed(47)).bfloat16().npu()
    codes, scale = h32_quant(x, False)
    gu = quant_mm(codes, scale, torch.cat((gate, up)), torch.cat((sg, su)))
    qmid = torch.empty((rows, up.shape[0]), dtype=torch.int8, device=x.device)
    smid = torch.empty((rows,), dtype=torch.float32, device=x.device)
    swiglu_h32_activation(
        gu,
        runner.limit,
        up.shape[0] % 256 == 0,
        out_codes=qmid,
        out_scales=smid,
    )
    expected = quant_mm(qmid, smid, down, sd).bfloat16().cpu().float()
    ids = torch.zeros((rows, 1), dtype=torch.int32, device=x.device)
    actual = runner(x, ids, torch.ones_like(ids, dtype=torch.float32)).cpu().float()
    delta = (actual - expected).norm() / expected.norm().clamp_min(1e-20)
    assert delta < 0.005, delta
    print(f"PASS streaming vs explicit W8A8 npu_quant_matmul M={rows} relative_l2={delta:.6g}", flush=True)


def check(experts, tp, tile):
    i, half = experts[0][0].shape
    h = 2 * half
    engine = torch.classes.nanovllm.QuaRotG32MoE(len(experts), h, i, tp, [], 2, 10.0)
    for e, parts in enumerate(experts):
        engine.load_expert(e, *parts)
        w1, s1, w3, s3, w2, s2 = parts
        native = (*pack_g32(torch.cat((w1, w3)), torch.cat((s1, s3))), *pack_g32(w2, s2))
        expected = torch.cat([t.view(torch.uint8).flatten() for t in native])
        exported = torch.empty_like(expected)
        engine.copy_expert_packed_npu(e, exported)
        assert engine.packed_layout() == [t.nbytes for t in native]
        assert torch.equal(exported, expected), "compact CPU->Cube export changed checkpoint bytes"
    runner = StreamedMoE(engine, h, i, len(experts), tile_rows=tile, slots=2)
    bridge = CPUBridge(engine)
    decoded = [decode(parts) for parts in experts]
    check_int8_gemm(runner, decoded[0])
    if h == 5120:
        full_tile = StreamedMoE(engine, h, i, len(experts), tile_rows=1024, slots=2, topk=1)
        check_int8_gemm(full_tile, decoded[0], rows=1025)
    stream = torch.npu.Stream()
    rng = torch.Generator().manual_seed(902)
    for m in (0, 1, tile + 1, 2 * tile + 3):
        x = torch.randn(m, h, generator=rng).bfloat16()
        ids = torch.randint(len(experts), (m, 3), generator=rng, dtype=torch.int32)
        weights = torch.rand(m, 3, generator=rng)
        if m:
            ids[0, :2] = 0
            ids[-1, -1] = -1
            weights[-1, -1] = torch.nan
        with torch.npu.stream(stream):
            device_args = x.npu(), ids.npu(), weights.npu()
            result = runner(*device_args)
            actual = result.cpu().float()
        expected = reference(x, ids, weights, decoded).bfloat16() if m else x
        delta = (actual - expected.float()).norm() / expected.float().norm().clamp_min(1e-20)
        assert delta < 0.01, (m, delta.item())
        print(f"PASS streamed G32 H={h} I={i} TP={tp} M={m} relative_l2={delta:.6g}", flush=True)
    with torch.npu.stream(stream):
        bridge.finish(bridge.start(*device_args))
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        out = bridge.finish(bridge.start(*device_args))
    for e in (0, len(experts) - 1):
        ids.fill_(e)
        weights.fill_(0.125)
        device_args[1].copy_(ids)
        device_args[2].copy_(weights)
        graph.replay()
        assert torch.equal(out.cpu(), engine.forward(x, ids, weights).bfloat16())
    print("PASS G32 shared callback Graph with changed routes", flush=True)
    if h == 256:
        from support.mxfp4 import engine_for, weights as mx_weights
        from references.mxfp4_prefill import reference as mx_reference

        sources = mx_weights(len(experts), h, i)
        draft = StreamedMoE(engine_for(sources, h, i), h, i, len(experts), tile_rows=tile, slots=2)
        assert draft.workspace.ring is runner.workspace.ring
        # Queue overlapping lifetimes from both formats and retire in reverse.
        ids = torch.randint(len(experts), ids.shape, generator=rng, dtype=torch.int32)
        device_args = x.npu(), ids.npu(), weights.npu()
        tickets = [(op, op.start(*device_args)) for op in (runner, draft, runner)]
        for op, ticket in reversed(tickets):
            actual = op.finish(ticket).cpu().float()
            expected = (
                reference(x, ids, weights, decoded)
                if op is runner
                else mx_reference(x, ids, weights, sources)
            ).bfloat16().float()
            assert (actual - expected).norm() / expected.norm().clamp_min(1e-20) < 0.01
        # Fail during a subsequent expert export after the first DMA, then
        # reuse the same slots from the other format.
        partial = torch.classes.nanovllm.QuaRotG32MoE(len(experts), h, i, tp, [], 2, 10.0)
        partial.load_expert(0, *experts[0])
        broken = StreamedMoE(partial, h, i, len(experts), tile_rows=tile, slots=2)
        try:
            broken(*device_args)
        except (RuntimeError, ValueError) as exc:
            assert "export" in str(exc)
        else:
            raise AssertionError("unloaded expert accepted")
        actual = draft(*device_args).cpu().float()
        expected = mx_reference(x, ids, weights, sources).float()
        assert (actual - expected).norm() / expected.norm().clamp_min(1e-20) < 0.005
        print("PASS shared G32/MXFP4 ring, queued tickets and failed export recovery", flush=True)


def _make_g32_experts(num_experts: int, h: int, i: int, seed: int):
    rng = torch.Generator().manual_seed(seed)

    def _factors(n, k):
        idx = torch.randint(0, 31, (n, k // 32), generator=rng)
        return torch.where(idx < 15, idx - 15, idx - 14).to(torch.int8).view(torch.uint8)

    def _units(n):
        signs = torch.where(torch.arange(n) % 2 == 0, 1.0, -1.0)
        return ((torch.rand((n, 1), generator=rng) * 0.02 + 0.005) * signs[:, None]).view(torch.uint8)

    out = []
    for _ in range(num_experts):
        w1 = torch.randint(0, 256, (i, h // 2), dtype=torch.uint8, generator=rng)
        s1 = torch.cat((_factors(i, h), _units(i)), dim=1).contiguous()
        w3 = torch.randint(0, 256, (i, h // 2), dtype=torch.uint8, generator=rng)
        s3 = torch.cat((_factors(i, h), _units(i)), dim=1).contiguous()
        w2 = torch.randint(0, 256, (h, i // 2), dtype=torch.uint8, generator=rng)
        s2 = torch.cat((_factors(h, i), _units(h)), dim=1).contiguous()
        out.append((w1, s1, w3, s3, w2, s2))
    return out


def _sylvester_h32_ref(
    x: torch.Tensor,
    ids: torch.Tensor,
    routing: torch.Tensor,
    experts,
    *,
    limit: float,
    interleaved: bool,
    mid_hadamard: int = 32,
):
    def _unpack_int4(raw):
        v = torch.stack((raw & 15, raw >> 4), -1).flatten(1).int()
        return (v ^ 8) - 8

    def _decode(parts):
        res = []
        for w, s in zip(parts[::2], parts[1::2]):
            unit = s[:, -4:].contiguous().view(torch.float32).flatten()
            factor = s[:, :-4].contiguous().view(torch.int8).int()
            values = (_unpack_int4(w).reshape(*factor.shape, 32) * factor[:, :, None]).flatten(1)
            res.append((values.to(torch.float64), unit))
        return res

    def _hadamard(t, inter, size):
        if inter:
            t = t.reshape(-1, 32, 8).transpose(1, 2).reshape_as(t)
        signs = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64)
        mat = signs
        n = 2
        while n < size:
            mat = torch.kron(mat, signs)
            n *= 2
        y = (t.double().reshape(-1, size) @ mat).reshape_as(t).float()
        peak = y.abs().amax(1, keepdim=True)
        scale = torch.where(peak > 0, peak / 127.0, 1.0)
        return torch.round(y * scale.reciprocal()).double(), scale

    def _proj(act, weight):
        codes, scale = act
        w, unit = weight
        return (((codes @ w.T).float() * unit) * scale).bfloat16().float()

    q, d = _hadamard(x, False, 32)
    out = torch.zeros_like(x, dtype=torch.float32)
    for e, parts in enumerate(experts):
        rows, slots = torch.where(ids == e)
        if not len(rows):
            continue
        gate, up, down = _decode(parts)
        a = _proj((q[rows], d[rows]), gate)
        b = _proj((q[rows], d[rows]), up)
        if limit > 0.0:
            a = a.clamp(max=limit)
            b = b.clamp(-limit, limit)
        mid = F.silu(a) * b
        y = _proj(_hadamard(mid, interleaved, mid_hadamard), down)
        out.index_add_(0, rows, y * routing[rows, slots, None])
    return out.bfloat16().float()


def check_batched_three_geometries():
    """Verify batched resident grouped GEMM, super-slot streaming, and warm-start across all 3 models."""
    configs = [
        # (name, H, I, E, K, limit, mid_hadamard, group_size, tile_rows, res_experts, M)
        # Qwen4-35B: interleaved=True, unclipped, midH=128, partial tail (18-6=12, 18%4=2)
        ("Qwen4-35B", 2048, 512, 18, 4, 0.0, 128, 4, 48, [1, 4, 7, 10, 13, 16], 97),
        # Qwen3.8-Next: non-256 I=640 interleaved=False, unclipped, midH=128, 1-expert tail
        ("Qwen3.8-Next", 2560, 640, 13, 5, 0.0, 128, 4, 64, [0, 3, 6, 9, 12], 83),
        # DeepSeek-V4.1: interleaved=True, clipped limit=10.0, midH=32, G=1 streamed + batched resident
        ("DeepSeek-V4.1", 5120, 2304, 6, 3, 10.0, 32, 1, 32, [1, 3, 5], 53),
    ]
    prev_group = os.environ.get("MOE_PREFILL_EXPERT_GROUP_SIZE")
    prev_tile = os.environ.get("MOE_PREFILL_BATCH_TILE_ROWS")
    try:
        for idx, (name, h, i, e_cnt, k, limit, mid_h, g_size, tile_rows, res_ids, m) in enumerate(configs):
            experts = _make_g32_experts(e_cnt, h, i, seed=3100 + idx)
            engine = torch.classes.nanovllm.QuaRotG32MoE(
                e_cnt, h, i, 2, [], 2, limit, (i % 256 == 0), True, mid_h
            )
            for e, parts in enumerate(experts):
                engine.load_expert(e, *parts)

            rng = torch.Generator().manual_seed(4200 + idx)
            x = torch.randn((m, h), generator=rng, dtype=torch.bfloat16)
            ids = torch.randint(0, e_cnt, (m, k), generator=rng, dtype=torch.int32)
            # Exercise duplicate expert on same token AND invalid -1/NaN route
            ids[0, :2] = 0
            ids[1, :2] = res_ids[0]
            weights = torch.rand((m, k), generator=rng, dtype=torch.float32)
            ids[-1, -1] = -1
            weights[-1, -1] = float("nan")

            x_d, ids_d, w_d = x.npu(), ids.npu(), weights.npu()

            # 1. Single-expert G=1 no-cache baseline reference on NPU
            os.environ["MOE_PREFILL_EXPERT_GROUP_SIZE"] = "1"
            os.environ["MOE_PREFILL_BATCH_TILE_ROWS"] = str(tile_rows)
            ref_runner = StreamedMoE(
                engine, h, i, e_cnt, tile_rows=tile_rows, slots=2, limit=limit, mid_hadamard=mid_h, topk=k
            )
            assert ref_runner.workspace.group_size == 1
            out_g1 = ref_runner(x_d, ids_d, w_d).cpu().float()
            out_fp64 = _sylvester_h32_ref(
                x, ids, weights, experts, limit=limit, interleaved=(i % 256 == 0), mid_hadamard=mid_h
            )

            # 2. Batched super-slot streaming (0% resident)
            os.environ["MOE_PREFILL_EXPERT_GROUP_SIZE"] = str(g_size)
            os.environ["MOE_PREFILL_BATCH_TILE_ROWS"] = str(tile_rows)
            batched_runner = StreamedMoE(
                engine, h, i, e_cnt, tile_rows=tile_rows, slots=4, limit=limit, mid_hadamard=mid_h, topk=k
            )
            assert batched_runner.workspace.group_size == g_size
            out_batched = batched_runner(x_d, ids_d, w_d).cpu().float()
            delta_g1 = (out_batched - out_g1).norm() / out_g1.norm().clamp_min(1e-20)
            delta_fp64 = (out_batched - out_fp64).norm() / out_fp64.norm().clamp_min(1e-20)
            assert delta_g1 < 1e-3, f"{name} batched vs G=1 mismatch: {delta_g1}"
            assert delta_fp64 < 1e-2, f"{name} batched vs FP64 mismatch: {delta_fp64}"

            # 3. Scattered resident skip (batched resident grouped GEMM) + super-slot streamed + warm-start promotion
            pool = UnifiedG32ExpertPool(
                h,
                i,
                UnifiedCacheConfig(
                    active_slots=len(res_ids) + 2,
                    spare_slots=2,
                    policy="cost_aware",
                    prefill_warmstart=True,
                ),
                device="npu:0",
                topk=k,
            )
            pool.register_layer(0, engine, e_cnt)
            pool.initialize(seed_uniform=False, seed_owners=[(0, r) for r in res_ids])
            torch.npu.synchronize()

            co_runner = StreamedMoE(
                engine,
                h,
                i,
                e_cnt,
                tile_rows=tile_rows,
                slots=4,
                limit=limit,
                mid_hadamard=mid_h,
                topk=k,
                cache_pool=pool,
                layer_id=0,
                prefill_warmstart=True,
            )
            tkt1 = co_runner.start(x_d, ids_d, w_d)
            out_co1 = co_runner.finish(tkt1).cpu().float()
            assert tkt1.resident_skips == len(res_ids)
            assert tkt1.streamed_experts == e_cnt - len(res_ids)
            assert tkt1.promoted_experts > 0, f"{name} expected warm-start promotions"
            delta_co1 = (out_co1 - out_g1).norm() / out_g1.norm().clamp_min(1e-20)
            assert delta_co1 < 1e-3, f"{name} co-resident pass1 vs G=1 mismatch: {delta_co1}"

            # Pass 2: promoted experts are now resident -> higher skip count, zero extra PCIe, exact parity!
            tkt2 = co_runner.start(x_d, ids_d, w_d)
            out_co2 = co_runner.finish(tkt2).cpu().float()
            assert tkt2.resident_skips == len(res_ids) + tkt1.promoted_experts
            delta_co2 = (out_co2 - out_g1).norm() / out_g1.norm().clamp_min(1e-20)
            assert delta_co2 < 1e-3, f"{name} co-resident pass2 vs G=1 mismatch: {delta_co2}"

            # 4. 100% resident (batched resident grouped GEMM ONLY, zero streaming)
            pool_full = UnifiedG32ExpertPool(
                h,
                i,
                UnifiedCacheConfig(active_slots=e_cnt, spare_slots=2, policy="static", prefill_warmstart=False),
                device="npu:0",
                topk=k,
            )
            pool_full.register_layer(0, engine, e_cnt)
            pool_full.initialize(seed_uniform=False, seed_owners=[(0, r) for r in range(e_cnt)])
            torch.npu.synchronize()
            full_runner = StreamedMoE(
                engine,
                h,
                i,
                e_cnt,
                tile_rows=tile_rows,
                slots=4,
                limit=limit,
                mid_hadamard=mid_h,
                topk=k,
                cache_pool=pool_full,
                layer_id=0,
                prefill_warmstart=False,
            )
            tkt_full = full_runner.start(x_d, ids_d, w_d)
            out_full = full_runner.finish(tkt_full).cpu().float()
            assert tkt_full.resident_skips == e_cnt and tkt_full.streamed_experts == 0
            delta_full = (out_full - out_g1).norm() / out_g1.norm().clamp_min(1e-20)
            assert delta_full < 1e-3, f"{name} 100% resident vs G=1 mismatch: {delta_full}"

            pool.close()
            pool_full.close()
            print(
                f"PASS {name} (H={h}, I={i}, E={e_cnt}, G={g_size}, inter={i%256==0}, limit={limit}): "
                f"batched_vs_g1={delta_g1:.3e}, vs_fp64={delta_fp64:.3e}, "
                f"coresident1={delta_co1:.3e} (promoted={tkt1.promoted_experts}), "
                f"coresident2={delta_co2:.3e} (skips={tkt2.resident_skips}/{e_cnt}), "
                f"full_res={delta_full:.3e}",
                flush=True,
            )
    finally:
        if prev_group is None:
            os.environ.pop("MOE_PREFILL_EXPERT_GROUP_SIZE", None)
        else:
            os.environ["MOE_PREFILL_EXPERT_GROUP_SIZE"] = prev_group
        if prev_tile is None:
            os.environ.pop("MOE_PREFILL_BATCH_TILE_ROWS", None)
        else:
            os.environ["MOE_PREFILL_BATCH_TILE_ROWS"] = prev_tile


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    experts = list(fixtures(256, 512))
    check([*experts, experts[0], experts[1]], 3, 16)
    check_batched_three_geometries()
    if args.model:
        check(list(checkpoint(args.model)), 4, 8)
