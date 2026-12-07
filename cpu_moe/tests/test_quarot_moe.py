"""Independent H32/H128 matrix and Option A signed-factor reference for the CPU routed MoE."""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open


def unpack(raw):
    v = torch.stack((raw & 15, raw >> 4), -1).flatten(1).int()
    return (v ^ 8) - 8


def decode(tensors):
    result = []
    for w, s in zip(tensors[::2], tensors[1::2]):
        unit = s[:, -4:].contiguous().view(torch.float32).flatten()
        factor = s[:, :-4].contiguous().view(torch.int8).int()
        values = (unpack(w).reshape(*factor.shape, 32) * factor[:, :, None]).flatten(1)
        result.append((values.to(torch.float64), unit))
    return result


def sylvester(size):
    signs = torch.tensor([[1., 1.], [1., -1.]], dtype=torch.float64)
    matrix = signs
    n = 2
    while n < size:
        matrix = torch.kron(matrix, signs)
        n *= 2
    assert n == size
    return matrix


def quantize(x, interleaved, hadamard_size=32):
    if interleaved:
        x = x.reshape(-1, 32, 8).transpose(1, 2).reshape_as(x)
    # Dense Sylvester matrix, independent of the kernel's butterfly and repack.
    matrix = sylvester(hadamard_size)
    y = (x.double().reshape(-1, hadamard_size) @ matrix).reshape_as(x).float()
    peak = y.abs().amax(1, keepdim=True)
    scale = torch.where(peak > 0, peak / 127, 1.)
    return torch.round(y * scale.reciprocal()).double(), scale


def projection(x, weight):
    codes, scale = x
    w, unit = weight
    return (((codes @ w.T).float() * unit) * scale).bfloat16().float()


def reference(x, ids, routing, weights, *, mid_hadamard=32, fp32_mid=False):
    q, d = quantize(x, False, 32)
    out = torch.zeros_like(x, dtype=torch.float)
    for e, (gate, up, down) in enumerate(weights):
        rows, slots = torch.where(ids == e)
        if not len(rows):
            continue
        source = q[rows], d[rows]
        a = projection(source, gate).clamp(max=10.)
        b = projection(source, up).clamp(-10., 10.)
        mid = torch.nn.functional.silu(a) * b
        if not fp32_mid:
            mid = mid.bfloat16()
        value = projection(quantize(mid, True, mid_hadamard), down)
        out.index_add_(0, rows, value * routing[rows, slots, None])
    return out


def fixtures(h, i):
    gen = torch.Generator().manual_seed(31)
    for _ in range(2):
        tensors = []
        for n, k in ((i, h), (i, h), (h, i)):
            w = torch.randint(256, (n, k // 2), dtype=torch.uint8, generator=gen)
            # Option A: signed int8 factors covering [-15..-1, +1..+16] and signed row units,
            # plus explicit extrema rows (q=-8, t=+16 -> -128; q=-8, t=-15 -> +120).
            idx = torch.randint(31, (n, k // 32), generator=gen)
            t = torch.where(idx < 15, idx - 15, idx - 14).to(torch.int8)
            w[0].fill_(0x88)  # q = -8 everywhere
            t[0].fill_(16)
            w[1].fill_(0x88)  # q = -8 everywhere
            t[1].fill_(-15)
            factors = t.view(torch.uint8)
            signs = torch.where(torch.arange(n) % 2 == 0, 1.0, -1.0)
            unit_f32 = torch.linspace(.0011, .0021, n) * signs
            unit = unit_f32.view(torch.uint8).reshape(n, 4)
            tensors.extend((w, torch.cat((factors, unit), 1)))
        yield tensors


def checkpoint(model):
    config = json.loads((model / "config.json").read_text())["text_config"]
    assert config["dsv41_target_moe_format"] == "quarot_h32_int4_g32_v1"
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    for e in range(2):
        tensors = []
        for proj in ("w1", "w3", "w2"):
            for kind in ("weight", "scale"):
                name = f"layers.0.ffn.experts.{e}.{proj}.{kind}"
                with safe_open(model / index[name], framework="pt") as f:
                    tensors.append(f.get_tensor(name).view(torch.uint8))
        yield tensors


def check(tensors, cases, shards, *, mid_hadamard=32):
    i, half_h = tensors[0][0].shape
    h = half_h * 2
    weights = [decode(parts) for parts in tensors]
    engines = []
    for tp in shards:
        engine = torch.classes.nanovllm.QuaRotG32MoE(2, h, i, tp, [], 2, 10., True, True, mid_hadamard)
        assert engine.mid_hadamard() == mid_hadamard
        for e, expert in enumerate(tensors):
            engine.load_expert(e, *expert)
        assert engine.packed_bytes() == sum(t.numel() for parts in tensors for t in parts)
        engines.append(engine)
    gen = torch.Generator().manual_seed(140)
    for m in cases:
        x = torch.randn(m, h, generator=gen).bfloat16()
        ids = torch.randint(2, (m, 3), dtype=torch.int32, generator=gen)
        routing = torch.rand(m, 3, generator=gen)
        if m > 1:
            x[0].zero_()
            x[1, h // 2] = 80
            ids[-1, 0] = -1
            routing[-1, 0] = torch.nan
        expected = reference(x, ids, routing, weights, mid_hadamard=mid_hadamard) if m else x.float()
        y = engines[0].forward(x, ids, routing)
        for engine in engines[1:]:
            assert torch.equal(engine.forward(x, ids, routing), y)
        diff = (y - expected).double()
        rel = float(diff.norm() / expected.double().norm().clamp_min(1e-30))
        assert rel < 0.001, (h, i, m, mid_hadamard, rel)
        print(f"H={h} I={i} M={m} TP={shards} midH={mid_hadamard} relative_l2={rel:.8g}", flush=True)
    # A failing worker on just one shard must not partially replace the expert.
    corrupt = [*tensors[0]]
    corrupt[1] = corrupt[1].clone()
    corrupt[1][-1, -4:] = 255
    try:
        engines[-1].load_expert(0, *corrupt)
    except (RuntimeError, ValueError) as exc:
        assert "unit" in str(exc), exc
    else:
        raise AssertionError("bad row unit accepted")
    assert torch.equal(engines[-1].forward(x, ids, routing), y)
    if len(x):
        ids.fill_(-1)
        assert engines[-1].forward(x, ids, routing).count_nonzero() == 0
        ids[0, 0] = 2
        try:
            engines[-1].forward(x, ids, routing)
        except (RuntimeError, ValueError) as exc:
            assert "route" in str(exc), exc
        else:
            raise AssertionError("invalid expert accepted")

        ids[0, 0] = 0
        routing[0, 0] = torch.nan
        try:
            engines[-1].forward(x, ids, routing)
        except (RuntimeError, ValueError) as exc:
            assert "coefficient" in str(exc), exc
        else:
            raise AssertionError("nonfinite active route coefficient accepted")


def check_npu(expert):
    import torch_npu  # noqa: F401

    from sglang.srt.hardware_backend.npu.dsv41.kernels.ops import int4_g32_a8
    from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.elementwise import PackedClippedSwiGLU
    from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.h32_quant import h32_quant

    torch.npu.set_device(0)
    i, half_h = expert[0].shape
    h = half_h * 2
    engine = torch.classes.nanovllm.QuaRotG32MoE(1, h, i, 4, [], 2, 10.)
    engine.load_expert(0, *expert)
    w1, s1, w3, s3, w2, s2 = expert
    gate_up = tuple(t[None].npu() for t in int4_g32_a8.pack_g32(torch.cat((w1, w3)), torch.cat((s1, s3))))
    down = tuple(t[None].npu() for t in int4_g32_a8.pack_g32(w2, s2))
    swiglu = PackedClippedSwiGLU(dimension=i, dtype="bf16")
    for m in (1, 7, 33):
        x = torch.randn(m, h, generator=torch.Generator().manual_seed(87 + m)).bfloat16()
        x[-1, 13] = 8
        cpu = engine.forward(x, torch.zeros((m, 1), dtype=torch.int32), torch.ones(m, 1))
        route = torch.tensor([1, m, 0, 0, 0, 0, m, 0], dtype=torch.int32).npu()
        q, scale = h32_quant(x.npu(), False)
        gate = q.new_empty((m, 2 * i), dtype=torch.bfloat16)
        int4_g32_a8.bind(q, gate_up, scale, route, out=gate)()
        q, scale = h32_quant(swiglu(gate), True)
        out = q.new_empty((m, h), dtype=torch.bfloat16)
        int4_g32_a8.bind(q, down, scale, route, out=out)()
        expected = out.cpu().float()
        delta = (cpu - expected).double()
        rel = float(delta.norm() / expected.double().norm())
        assert rel < .001, rel
        print(f"910B M={m} relative_l2={rel:.8g}, max_abs={delta.abs().max().item():.8g}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", required=True, type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument(
        "--npu-reference", action="store_true",
        help="compare a real expert with SGLang on the selected 910B",
    )
    args = p.parse_args()
    if args.npu_reference and not args.model:
        p.error("--npu-reference requires --model")
    torch.set_num_threads(1)
    torch.ops.load_library(str(args.library.resolve()))
    fx = list(fixtures(320, 512))
    for mid_h in (32, 128):
        check(fx, (0, 1, 2, 3, 4, 5, 9, 33, 257), (1, 3, 4), mid_hadamard=mid_h)
    if args.model:
        experts = list(checkpoint(args.model))
        check(experts, (1, 7), (1, 4))
        if args.npu_reference:
            check_npu(experts[0])


if __name__ == "__main__":
    main()
