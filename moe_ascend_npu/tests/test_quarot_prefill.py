"""G32 CPU export, streamed INT8 expert execution and Graph callback coexistence."""
import argparse
from pathlib import Path

import torch
import torch_npu
import nanovllm_ext

from cpu_moe.tests.test_quarot_moe import checkpoint, decode, fixtures, reference
from moe_ascend_npu.offload.bridge import CPUBridge
from moe_ascend_npu.offload.prefill import StreamedMoE
from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.int4_g32_a8 import pack_g32


def check_int8_gemm(runner, expert, rows=33):
    # Unpacked INT8 is an independent device oracle, only in this test.
    from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.h32_quant import h32_quant
    from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.elementwise import PackedClippedSwiGLU
    from sglang.srt.hardware_backend.npu.utils import npu_format_cast

    (gate, sg), (up, su), (down, sd) = expert
    def quant_mm(codes, scale, weight, unit):
        w8 = npu_format_cast(weight.to(torch.int8).npu().T.contiguous())
        return torch.ops.npu.npu_quant_matmul(codes, w8, unit.npu(),
                                              pertoken_scale=scale, output_dtype=torch.bfloat16)
    x = torch.randn(rows, gate.shape[1], generator=torch.Generator().manual_seed(47)).bfloat16().npu()
    codes, scale = h32_quant(x, False)
    gu = quant_mm(codes, scale, torch.cat((gate, up)), torch.cat((sg, su)))
    mid = PackedClippedSwiGLU(dimension=up.shape[0], dtype="bf16")(gu)
    codes, scale = h32_quant(mid, True)
    expected = quant_mm(codes, scale, down, sd).bfloat16().cpu().float()
    ids = torch.zeros((rows, 1), dtype=torch.int32, device=x.device)
    actual = runner(x, ids, torch.ones_like(ids, dtype=torch.float32)).cpu().float()
    delta = (actual - expected).norm() / expected.norm().clamp_min(1e-20)
    assert delta < .005, delta
    print(f"PASS streaming vs explicit W8A8 npu_quant_matmul M={rows} relative_l2={delta:.6g}", flush=True)

def check(experts, tp, tile):
    i, half = experts[0][0].shape
    h = 2 * half
    engine = torch.classes.nanovllm.QuaRotG32MoE(len(experts), h, i, tp, [], 2, 10.)
    for e, parts in enumerate(experts):
        engine.load_expert(e, *parts)
        w1, s1, w3, s3, w2, s2 = parts
        native = (*pack_g32(torch.cat((w1, w3)), torch.cat((s1, s3))), *pack_g32(w2, s2))
        expected = torch.cat([t.view(torch.uint8).flatten() for t in native])
        exported = torch.empty_like(expected)
        engine.copy_expert_packed_npu(e, exported)
        assert engine.packed_layout() == [t.nbytes for t in native]
        assert torch.equal(exported, expected), "compact CPU→Cube export changed checkpoint bytes"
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
        assert delta < .005, (m, delta.item())
        print(f"PASS streamed G32 H={h} I={i} TP={tp} M={m} relative_l2={delta:.6g}", flush=True)
    with torch.npu.stream(stream):
        bridge.finish(bridge.start(*device_args))
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        out = bridge.finish(bridge.start(*device_args))
    for e in (0, len(experts) - 1):
        ids.fill_(e)
        weights.fill_(.125)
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
            expected = (reference(x, ids, weights, decoded) if op is runner else
                        mx_reference(x, ids, weights, sources)).bfloat16().float()
            assert (actual - expected).norm() / expected.norm().clamp_min(1e-20) < .005
        # Fail during a subsequent expert export after the first DMA, then
        # reuse the same slots from the other format.
        partial = torch.classes.nanovllm.QuaRotG32MoE(len(experts), h, i, tp, [], 2, 10.)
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
        assert (actual - expected).norm() / expected.norm().clamp_min(1e-20) < .005
        print("PASS shared G32/MXFP4 ring, queued tickets and failed export recovery", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    experts = list(fixtures(256, 512))
    check([*experts, experts[0], experts[1]], 3, 16)
    if args.model:
        check(list(checkpoint(args.model)), 4, 8)
