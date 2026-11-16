"""Standalone CPU-export / 910B streaming MoE qualification. No server/JIT."""

import argparse
import importlib
import json
import struct
from pathlib import Path
from unittest.mock import patch

import torch
from moe_ascend_npu.offload.prefill_ops import MXFP4PrefillOps
from moe_ascend_npu.offload.prefill import StreamedMXFP4MoE
from references.mxfp4_prefill import dequantize, reference
from support.mxfp4 import check, engine_for, weights


def decode_geometry():
    # Full 1024-column tiles followed by compact tails, including every real
    # CPU TP shard width (I=2304 -> K=2304/1152/576/288 for down).
    h, inter = 1280, 2304
    expert = weights(1, h, inter)[0]
    expected_gu = torch.cat([dequantize(*expert[j : j + 2]) for j in (0, 2)])
    expected_down = dequantize(*expert[4:6])
    for tp in (1, 2, 4, 8):
        engine = engine_for([expert], h, inter, tp=tp)
        op = MXFP4PrefillOps(engine.packed_layout(), h, inter)
        assert engine.packed_npu_abi() == op.library.mxfp4_packed_abi() == 4
        host = torch.empty(op.bytes, dtype=torch.uint8, pin_memory=True)
        engine.copy_expert_packed_npu(0, host)
        packed = host.npu()
        gu = torch.full(
            (2 * inter, h), float("nan"), dtype=torch.bfloat16, device="npu"
        )
        down = torch.full((h, inter), float("nan"), dtype=torch.bfloat16, device="npu")
        for replay in (False, True):
            if replay:
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    op.decode(packed, gu, down)
                gu.fill_(float("nan"))
                down.fill_(float("nan"))
                graph.replay()
            else:
                op.decode(packed, gu, down)
            assert torch.equal(
                gu.cpu().view(torch.int16), expected_gu.view(torch.int16)
            )
            assert torch.equal(
                down.cpu().view(torch.int16), expected_down.view(torch.int16)
            )
        print(
            f"PASS rank decoder full/tail tiles, CPU TP={tp}, eager/Graph", flush=True
        )


def scale_boundaries(op, h, inter):
    expert = []
    for n, k in ((inter, h), (inter, h), (h, inter)):
        codes = (torch.arange(n * k // 2) % 256).byte().reshape(n, k // 2)
        scales = (torch.arange(n * k // 32) % 255).byte().reshape(n, k // 32)
        expert += [codes, scales]
    engine = engine_for([expert], h, inter)
    packed = torch.empty(op.bytes, dtype=torch.uint8)
    engine.copy_expert_packed_npu(0, packed)
    gu = torch.empty((2 * inter, h), dtype=torch.bfloat16, device="npu")
    down = torch.empty((h, inter), dtype=torch.bfloat16, device="npu")
    op.decode(packed.npu(), gu, down)
    for actual, expected in (
        (gu.cpu(), torch.cat([dequantize(*expert[j : j + 2]) for j in (0, 2)])),
        (down.cpu(), dequantize(*expert[4:6])),
    ):
        different = actual.view(torch.int16) != expected.view(torch.int16)
        if different.any():
            where = different.nonzero()[:8]
            raise AssertionError(
                (
                    "all E8M0 scales / signed zero",
                    different.sum().item(),
                    [
                        (p.tolist(), actual[tuple(p)].item(), expected[tuple(p)].item())
                        for p in where
                    ],
                )
            )
    print(
        "PASS every finite E8M0 scale (0..254), FP4 signed zero and BF16 overflow",
        flush=True,
    )


def graph_chain(engine, experts, op, host, packed, gu, down):
    rows, topk = 6, 2
    x = torch.randn(rows, op.h).bfloat16().npu()
    order = torch.arange(rows * topk, device="npu", dtype=torch.int32)
    routes = torch.full((rows, topk), 0.5, device="npu")
    gathered = torch.empty((rows * topk, op.h), dtype=torch.bfloat16, device="npu")
    gateup = torch.empty((rows * topk, 2 * op.i), dtype=torch.bfloat16, device="npu")
    activated = torch.empty((rows * topk, op.i), dtype=torch.bfloat16, device="npu")
    y = torch.empty_like(gathered)
    output = torch.empty((rows, op.h), device="npu")

    def execute():
        output.zero_()
        op.decode(packed, gu, down)
        op.gather(x, order, gathered, 0)
        torch.mm(gathered, gu.t(), out=gateup)
        op.activate(gateup, activated)
        torch.mm(activated, down.t(), out=y)
        op.scatter(y, order, routes, output, 0)

    def submit():
        output.zero_()
        op.decode(packed, gu, down)
        torch.ops.moe_offload.mxfp4_prefill_expert(
            x,
            order,
            routes,
            output,
            gu,
            down,
            gathered,
            gateup,
            activated,
            y,
            0,
            rows * topk,
            10.0,
        )

    for function, label in ((execute, "primitives"), (submit, "C++ submit bridge")):
        function()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            function()
        for expert in (0, 4):
            engine.copy_expert_packed_npu(expert, host)
            packed.copy_(host, non_blocking=True)
            source = torch.randn(rows, op.h).bfloat16()
            x.copy_(source)
            graph.replay()
            expected = reference(
                source,
                torch.zeros(rows, topk, dtype=torch.int32),
                routes.cpu(),
                [experts[expert]],
            )
            check(
                output.bfloat16(),
                expected,
                f"decode/gather/GEMM/SiLU/GEMM/scatter Graph replay: {label}",
            )


def checkpoint(model):
    weight_map = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    headers = {}

    def read(name):
        path = model / weight_map[name]
        if path not in headers:
            with path.open("rb") as stream:
                length = struct.unpack("<Q", stream.read(8))[0]
                headers[path] = (8 + length, json.loads(stream.read(length)))
        base, header = headers[path]
        spec = header[name]
        assert spec["dtype"] in ("I8", "U8", "F8_E8M0")
        lo, hi = spec["data_offsets"]
        with path.open("rb") as stream:
            stream.seek(base + lo)
            data = bytearray(stream.read(hi - lo))
        return torch.frombuffer(data, dtype=torch.uint8).reshape(spec["shape"])

    experts = []
    for expert in (0, 1, 2):
        pieces = []
        for projection in ("w1", "w3", "w2"):
            stem = f"layers.0.ffn.experts.{expert}.{projection}"
            pieces.extend((read(stem + ".weight"), read(stem + ".scale")))
        experts.append(pieces)
    h, inter = experts[0][0].shape[1] * 2, experts[0][0].shape[0]
    engine = engine_for(experts, h, inter)
    runner = StreamedMXFP4MoE(engine, h, inter, len(experts))
    for rows in (1, 6, 33):
        x = torch.randn(rows, h).bfloat16()
        ids = (torch.arange(rows * 6).reshape(rows, 6) % 3).int()
        routes = torch.rand(rows, 6) / 6
        expected = reference(x, ids, routes, experts)
        check(
            runner(x.npu(), ids.npu(), routes.npu()),
            expected,
            f"real checkpoint, M={rows}",
        )


def main():
    importlib.import_module("nanovllm_ext")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        help="also test three real layer-0 experts, without loading the model",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    h, inter, count = 256, 384, 7  # down K=96 exercises partial 1024-column tiles.
    experts = weights(count, h, inter)
    engine = engine_for(experts, h, inter)
    op = MXFP4PrefillOps(engine.packed_layout(), h, inter)
    assert op.bytes == 3 * h * inter * 17 // 32
    host = torch.empty(op.bytes, dtype=torch.uint8, pin_memory=True)
    packed = torch.empty(op.bytes, dtype=torch.uint8, device="npu")
    gu = torch.empty((2 * inter, h), dtype=torch.bfloat16, device="npu")
    down = torch.empty((h, inter), dtype=torch.bfloat16, device="npu")
    for expert in (0, 6, 2):
        engine.copy_expert_packed_npu(expert, host)
        packed.copy_(host, non_blocking=True)
        op.decode(packed, gu, down)
        assert torch.equal(
            gu.cpu(),
            torch.cat([dequantize(*experts[expert][j : j + 2]) for j in (0, 2)]),
        )
        assert torch.equal(down.cpu(), dequantize(*experts[expert][4:6]))
    print(
        "PASS exact decode: INT4 cast, all nibbles, 4 NUMA shards, partial down K",
        flush=True,
    )
    # Stable-address decoder Graph with changed packed contents.
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        op.decode(packed, gu, down)
    for expert in (1, 4, 0):
        engine.copy_expert_packed_npu(expert, host)
        packed.copy_(host, non_blocking=True)
        graph.replay()
        assert torch.equal(down.cpu(), dequantize(*experts[expert][4:6]))
    print("PASS decoder Graph replay with updated compressed bytes", flush=True)
    graph_chain(engine, experts, op, host, packed, gu, down)
    scale_boundaries(op, h, inter)
    decode_geometry()
    runner = StreamedMXFP4MoE(engine, h, inter, count, tile_rows=64)
    rng = torch.Generator().manual_seed(98)
    stream = torch.npu.Stream()
    for rows in (0, 1, 6, 8, 33, 129, 1025):
        x = torch.randn(rows, h, generator=rng).bfloat16()
        ids = torch.randint(0, count, (rows, 6), dtype=torch.int32, generator=rng)
        route = torch.rand(rows, 6, generator=rng) / 6
        if rows:
            ids[0] = torch.tensor([0, 0, 0, 2, 2, 3])
            if rows > 1:
                ids[-1] = -1
                route[-1] = float("nan")
        expected = reference(x, ids, route, experts)
        with torch.npu.stream(stream):
            actual = runner(x.to("npu"), ids.to("npu"), route.to("npu"))
        stream.synchronize()
        check(
            actual,
            expected,
            f"M={rows} duplicate slots/padding/ring reuse/nondefault stream",
        )
    shared = StreamedMXFP4MoE(engine, h, inter, count, tile_rows=64)
    assert runner.workspace is shared.workspace
    other_weights = weights(count, h, inter, seed=712)
    other = StreamedMXFP4MoE(
        engine_for(other_weights, h, inter), h, inter, count, tile_rows=64
    )
    assert other.workspace is runner.workspace
    source = torch.randn(8, h).bfloat16()
    ids = torch.randint(0, count, (8, 6), dtype=torch.int32)
    routes = torch.rand(8, 6) / 6
    tensors = [t.npu() for t in (source, ids, routes)]
    first = runner.start(*tensors)
    second = other.start(*tensors)
    check(
        other.finish(second),
        reference(source, ids, routes, other_weights),
        "shared workspace, different layer weights",
    )
    check(
        runner.finish(first),
        reference(source, ids, routes, experts),
        "queued tickets preserve earlier output",
    )
    # Every slot repeats, including across the 64-row expert tile boundary.
    x = torch.randn(33, h).bfloat16()
    ids = torch.zeros(33, 6, dtype=torch.int32)
    route = torch.rand(33, 6) / 6
    expected = reference(x, ids, route, experts)
    with patch.object(
        runner.workspace, "_stage", wraps=runner.workspace._stage
    ) as stage:
        actual = runner(x.to("npu"), ids.to("npu"), route.to("npu"))
        actual.cpu()
        assert stage.call_count == 1
        assert stage.call_args.args[1] == 0
    check(actual, expected, "one active expert, cross-tile duplicate reduction")
    try:
        bad = ids.to("npu")
        bad[0, 0] = count
        runner(x.to("npu"), bad, route.to("npu"))
    except ValueError:
        pass
    else:
        raise AssertionError("invalid route accepted")
    print(
        "PASS active-only transfers, shared bounded workspace, rejected invalid routes",
        flush=True,
    )
    for bad in (
        torch.empty(op.bytes - 1, dtype=torch.uint8),
        torch.empty(op.bytes, dtype=torch.int8),
        torch.empty(op.bytes * 2, dtype=torch.uint8)[::2],
    ):
        try:
            engine.copy_expert_packed_npu(0, bad)
        except (RuntimeError, ValueError):
            pass
        else:
            raise AssertionError("invalid packed export accepted")
    unloaded = torch.classes.nanovllm.MXFP4MoE(1, h, inter, 4, [], 2, 10.0, True)
    try:
        unloaded.copy_expert_packed_npu(0, host)
    except (RuntimeError, ValueError):
        pass
    else:
        raise AssertionError("unloaded packed export accepted")
    print("PASS packed export rejects invalid buffers and unloaded expert", flush=True)
    for owner in runner.workspace.host_owners:
        assert owner.tensor.is_pinned()
        assert set(owner.page_nodes(1024)) == {runner.workspace.numa_node}
    print(
        f"PASS registered ring remains on NUMA{runner.workspace.numa_node} after NUMA-worker repacks",
        flush=True,
    )
    if args.model:
        checkpoint(args.model)
    production_routing_plan()


def production_routing_plan():
    """Consume current SGLang's fused INT32 Router plan without re-bucketing."""
    from sglang.srt.hardware_backend.npu.dsv41.kernels.ops import Router

    h, inter, count = 256, 384, 384
    experts = weights(count, h, inter, seed=713)
    runner = StreamedMXFP4MoE(engine_for(experts, h, inter), h, inter, count, tile_rows=64)
    router = Router()
    for rows in (6, 33):
        x = torch.randn(rows, h).bfloat16()
        logits = torch.randn(rows, count, device="npu")
        valid = torch.tensor([rows - 1], dtype=torch.int32, device="npu")
        plan = router.route(logits, torch.zeros(count, device="npu"), valid_rows=valid)
        ticket = runner.start(x.npu(), plan.ids, plan.weights, routing_plan=plan)
        check(runner.finish(ticket), reference(x, plan.ids, plan.weights, experts),
              f"SGLang INT32 Router plan M={rows}, masked final row")
    print("PASS current SGLang Router → streaming prefill plan", flush=True)


if __name__ == "__main__":
    main()
