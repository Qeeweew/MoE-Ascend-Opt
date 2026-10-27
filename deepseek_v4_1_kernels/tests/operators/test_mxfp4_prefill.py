"""Standalone CPU-export / 910B streaming MoE qualification. No server/JIT."""

import argparse
import ctypes as C
import json
from pathlib import Path
import struct

import torch
import torch_npu
import nanovllm_ext  # noqa: F401

from deepseek_v4_1_kernels.ops.mxfp4_prefill import MXFP4PrefillOps
from deepseek_v4_1_kernels.runtime.mxfp4_prefill import StreamedMXFP4MoE
from deepseek_v4_1_kernels.tests.references.mxfp4_prefill import dequantize, reference


def weights(count, h, inter, seed=711):
    rng = torch.Generator().manual_seed(seed)
    result = []
    for _ in range(count):
        expert = []
        for n, k in ((inter, h), (inter, h), (h, inter)):
            expert += [
                torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=rng),
                torch.randint(116, 124, (n, k // 32), dtype=torch.uint8, generator=rng),
            ]
        result.append(expert)
    return result


def engine_for(experts, h, inter, tp=4):
    engine = torch.classes.nanovllm.MXFP4MoE(
        len(experts), h, inter, tp, [], 2, 10.0, True
    )
    for i, expert in enumerate(experts):
        engine.load_expert(i, *expert)
    return engine


def check(actual, expected, label):
    actual = actual.cpu().float()
    expected = expected.float()
    relative = ((actual - expected).norm() / expected.norm().clamp_min(1e-20)).item()
    maximum = (actual - expected).abs().max().item() if actual.numel() else 0.0
    peak = expected.abs().max().item() if expected.numel() else 0.0
    assert relative < 0.008 and maximum < 0.03 + 0.035 * peak, (
        label,
        relative,
        maximum,
    )
    print(
        f"PASS {label}: relative_l2={relative:.6g}, max_abs={maximum:.6g}", flush=True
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
    order = torch.arange(rows * topk, device="npu")
    routes = torch.full((rows, topk), 0.5, device="npu")
    gathered = torch.empty((rows * topk, op.h), dtype=torch.bfloat16, device="npu")
    gateup = torch.empty((rows * topk, 2 * op.i), dtype=torch.bfloat16, device="npu")
    activated = torch.empty((rows * topk, op.i), dtype=torch.bfloat16, device="npu")
    y = torch.empty_like(gathered)
    output = torch.empty((rows, op.h), device="npu")

    def execute():
        output.zero_()
        op.decode(packed, gu, down)
        op.gather(x, order, gathered, 0, rows * topk, topk)
        torch.mm(gathered, gu.t(), out=gateup)
        op.activate(gateup, activated, rows * topk)
        torch.mm(activated, down.t(), out=y)
        op.scatter(y, order, routes, output, 0, rows * topk, topk)

    functions = [
        C.cast(fn, C.c_void_p).value for fn in (op._gather, op._activate, op._scatter)
    ]

    def submit():
        output.zero_()
        op.decode(packed, gu, down)
        torch.ops.nanovllm.mxfp4_prefill_expert(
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
            op.cores,
            functions,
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
    check(
        runner(x.to("npu"), ids.to("npu"), route.to("npu")),
        expected,
        "one active expert, cross-tile duplicate reduction",
    )
    assert runner.last_routes["active_experts"] == 1
    assert runner.last_routes["weight_bytes"] == op.bytes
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


if __name__ == "__main__":
    main()
