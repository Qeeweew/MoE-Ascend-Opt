"""Multi-geometry verification for generalized CPU QuaRotG32MoE (Option A + H128) & NPU CubeExport.

Covers:
  - Qwen4-35B-A3B:        H=2048, I=512,  E=256, K=8,  clip=inf/0.0, interleaved=True/False, midH=32/128
  - Qwen3.8-Flash-Next:   H=2560, I=640,  E=512, K=10, clip=inf,     interleaved=False,      midH=32/128
  - DeepSeek-V4.1-Flash:  H=5120, I=2304, E=384, K=6,  clip=10.0,    interleaved=True,       midH=32
  - Edge stripe sizes:    (H=256, I=512), (H=320, I=192)
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch


def unpack_signed_nibble(raw):
    v = torch.stack((raw & 15, raw >> 4), -1).flatten(1).int()
    return (v ^ 8) - 8


def decode_expert(parts):
    result = []
    for w, s in zip(parts[::2], parts[1::2]):
        unit = s[:, -4:].contiguous().view(torch.float32).flatten()
        factor = s[:, :-4].contiguous().view(torch.int8).int()
        values = (unpack_signed_nibble(w).reshape(*factor.shape, 32) * factor[:, :, None]).flatten(1)
        result.append((values.to(torch.float64), unit))
    return result


def sylvester(size: int):
    signs = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64)
    m = signs
    n = 2
    while n < size:
        m = torch.kron(m, signs)
        n *= 2
    assert n == size
    return m


H_MATS = {32: sylvester(32), 128: sylvester(128)}


def quantize_hadamard(x, interleaved, hadamard_size=32):
    if interleaved:
        x = x.reshape(-1, 32, 8).transpose(1, 2).reshape_as(x)
    y = (x.double().reshape(-1, hadamard_size) @ H_MATS[hadamard_size]).reshape_as(x).float()
    peak = y.abs().amax(1, keepdim=True)
    scale = torch.where(peak > 0, peak / 127.0, 1.0)
    return torch.round(y * scale.reciprocal()).double(), scale


def proj_ref(x, weight):
    codes, scale = x
    w, unit = weight
    return (((codes @ w.T).float() * unit) * scale).bfloat16().float()


def reference_moe(x, ids, routing, weights, *, limit, gate_up_interleaved, mid_hadamard=32):
    if x.shape[0] == 0:
        return x.float()
    q, d = quantize_hadamard(x, False, 32)
    out = torch.zeros_like(x, dtype=torch.float32)
    clip = math.isfinite(limit) and limit > 0.0
    for e, (gate, up, down) in enumerate(weights):
        rows, slots = torch.where(ids == e)
        if not len(rows):
            continue
        source = q[rows], d[rows]
        a = proj_ref(source, gate)
        b = proj_ref(source, up)
        if clip:
            a = a.clamp(max=limit)
            b = b.clamp(-limit, limit)
        mid = (torch.nn.functional.silu(a) * b).bfloat16()
        value = proj_ref(quantize_hadamard(mid, gate_up_interleaved, mid_hadamard), down)
        out.index_add_(0, rows, value * routing[rows, slots, None])
    return out


def pack_g32_ref(codes, metadata):
    """Exact Option A reference matching quant_gemm/int4_g32_grouped/plan.h for any depth%64==0, width%64==0."""
    width, packed = codes.shape
    depth = 2 * packed
    assert depth % 64 == 0 and width % 64 == 0
    assert metadata.shape == (width, depth // 32 + 4)
    stripe = next(
        size for size in range(128 if depth < width else 256, 0, -64) if width % size == 0
    )
    groups = depth // 32
    panels = (
        codes.numpy().reshape(-1, stripe // 32, 32, groups, 16).transpose(0, 3, 1, 4, 2)
    )
    even, odd = panels[..., ::2], panels[..., 1::2]
    slab = np.empty(even.shape[:-1] + (2, 16), np.uint8)
    slab[..., 0, :] = (even & 15) | (odd << 4)
    slab[..., 1, :] = (even >> 4) | (odd & 240)
    data = metadata.numpy()
    factors = np.ascontiguousarray(
        data[:, :-4].reshape(width // stripe, stripe, groups).transpose(0, 2, 1)
    )
    channel = data[:, -4:].copy().view("<f4").reshape(-1)
    assert np.all(np.isfinite(channel) & (channel != 0))
    return tuple(torch.from_numpy(v.reshape(-1)) for v in (slab, factors, channel))


def make_fixtures(h, i, count=4, seed=31):
    gen = torch.Generator().manual_seed(seed)
    experts = []
    for e in range(count):
        parts = []
        for n, k in ((i, h), (i, h), (h, i)):
            w = torch.randint(256, (n, k // 2), dtype=torch.uint8, generator=gen)
            idx = torch.randint(31, (n, k // 32), generator=gen)
            t = torch.where(idx < 15, idx - 15, idx - 14).to(torch.int8)
            # Option A corner rows: q=-8,t=+16 (-128); q=-8,t=-15 (+120); q=+7,t=-15 (-105)
            w[0].fill_(0x88)
            t[0].fill_(16)
            w[1].fill_(0x88)
            t[1].fill_(-15)
            w[2].fill_(0x77)
            t[2].fill_(-15)
            factors = t.view(torch.uint8)
            signs = torch.where((torch.arange(n) + e) % 2 == 0, 1.0, -1.0)
            unit_f32 = torch.linspace(0.0008 + 0.0002 * e, 0.0021 + 0.0002 * e, n) * signs
            unit = unit_f32.view(torch.uint8).reshape(n, 4)
            parts.extend((w, torch.cat((factors, unit), 1)))
        experts.append(parts)
    return experts


def check_validation():
    # NaN limit rejected
    try:
        torch.classes.nanovllm.QuaRotG32MoE(4, 256, 256, 1, [], 2, float("nan"))
        raise AssertionError("NaN limit accepted")
    except (RuntimeError, ValueError):
        pass
    # gate_up_interleaved=True with I%256 != 0 rejected
    try:
        torch.classes.nanovllm.QuaRotG32MoE(4, 2560, 640, 1, [], 2, float("inf"), True, True)
        raise AssertionError("interleaved=True with I=640 accepted")
    except (RuntimeError, ValueError):
        pass
    # Non-64-aligned I rejected
    try:
        torch.classes.nanovllm.QuaRotG32MoE(4, 256, 96, 1, [], 2, 0.0, False, True)
        raise AssertionError("I=96 accepted")
    except (RuntimeError, ValueError):
        pass
    # Invalid mid_hadamard rejected
    try:
        torch.classes.nanovllm.QuaRotG32MoE(4, 256, 256, 1, [], 2, 0.0, True, True, 64)
        raise AssertionError("mid_hadamard=64 accepted")
    except (RuntimeError, ValueError):
        pass
    # mid_hadamard=128 with I%128 != 0 rejected
    try:
        torch.classes.nanovllm.QuaRotG32MoE(4, 320, 192, 1, [], 2, 0.0, False, True, 128)
        raise AssertionError("mid_hadamard=128 with I=192 accepted")
    except (RuntimeError, ValueError):
        pass
    # Default auto-interleaved and default mid_hadamard=32 behavior
    e640 = torch.classes.nanovllm.QuaRotG32MoE(4, 2560, 640, 1, [], 2, float("inf"))
    assert e640.gate_up_interleaved() is False
    assert e640.mid_sign_folded() is True
    assert e640.mid_hadamard() == 32
    e640_h128 = torch.classes.nanovllm.QuaRotG32MoE(4, 2560, 640, 1, [], 2, float("inf"), False, True, 128)
    assert e640_h128.mid_hadamard() == 128
    e512 = torch.classes.nanovllm.QuaRotG32MoE(4, 2048, 512, 1, [], 2, 0.0)
    assert e512.gate_up_interleaved() is True
    assert e512.mid_hadamard() == 32
    e512_nat = torch.classes.nanovllm.QuaRotG32MoE(4, 2048, 512, 1, [], 2, -1.0, False, False, 128)
    assert e512_nat.gate_up_interleaved() is False
    assert e512_nat.mid_sign_folded() is False
    assert e512_nat.mid_hadamard() == 128
    print("PASS validation & default argument contracts", flush=True)


def check_geometry(name, e_total, h, i, k, limit, interleaved, mid_hadamard=32, *, test_npu=False):
    loaded = 4
    fixtures = make_fixtures(h, i, count=loaded, seed=101 + i + mid_hadamard)
    decoded = [decode_expert(p) for p in fixtures]

    # Build TP=1 and TP=4 engines (or available NUMA nodes)
    eng1 = torch.classes.nanovllm.QuaRotG32MoE(e_total, h, i, 1, [], 4, limit, interleaved, True, mid_hadamard)
    eng4 = torch.classes.nanovllm.QuaRotG32MoE(e_total, h, i, 4, [], 4, limit, interleaved, True, mid_hadamard)
    assert eng1.gate_up_interleaved() == interleaved
    assert eng1.mid_hadamard() == mid_hadamard and eng4.mid_hadamard() == mid_hadamard
    for e in range(loaded):
        eng1.load_expert(e, *fixtures[e])
        eng4.load_expert(e, *fixtures[e])

    # 1. Bit-exact copy_expert_packed_npu check against Option A pack_g32_ref
    for e in (0, loaded - 1):
        w1, s1, w3, s3, w2, s2 = fixtures[e]
        native = (*pack_g32_ref(torch.cat((w1, w3)), torch.cat((s1, s3))), *pack_g32_ref(w2, s2))
        expected_packed = torch.cat([t.view(torch.uint8).flatten() for t in native])
        assert eng4.packed_layout() == [t.nbytes for t in native], (name, eng4.packed_layout(), [t.nbytes for t in native])
        for eng in (eng1, eng4):
            exported = torch.empty_like(expected_packed)
            eng.copy_expert_packed_npu(e, exported)
            assert torch.equal(exported, expected_packed), f"{name}: copy_expert_packed_npu mismatch for expert {e}"
    print(f"PASS {name} ({h},{i}) interleaved={interleaved} midH={mid_hadamard} copy_expert_packed_npu BIT-EXACT", flush=True)

    # 2. Numerical accuracy + TP=1==TP=4 parity + partial routes (-1) + skewed routing
    gen = torch.Generator().manual_seed(777 + i + mid_hadamard)
    for m in (0, 1, 2, 4, 6, 8, 16, 32):
        x = torch.randn(m, h, generator=gen).bfloat16()
        # Inject large activations to verify unclipped vs clipped SwiGLU behavior!
        if m >= 2:
            x[0] *= 3.0
            x[1].zero_()
        ids = torch.randint(loaded, (m, k), dtype=torch.int32, generator=gen)
        weights = torch.rand(m, k, generator=gen)
        # Skewed & partial-route scenarios
        if m >= 1:
            mask = torch.rand(m, k, generator=gen) < 0.5
            ids[mask] = -1
            weights[mask] = float("nan")
            if m >= 8:
                ids[:10 if m >= 10 else m, 0] = 0
                weights[:10 if m >= 10 else m, 0] = 0.25
            ids[0, -1] = 1
            weights[0, -1] = 0.5
        y1 = eng1.forward(x, ids, weights)
        y4 = eng4.forward(x, ids, weights)
        assert torch.equal(y1, y4), f"{name} M={m} midH={mid_hadamard}: TP1 vs TP4 mismatch"
        ref = reference_moe(
            x, ids, weights, decoded, limit=limit, gate_up_interleaved=interleaved, mid_hadamard=mid_hadamard
        )
        denom = ref.double().norm().clamp_min(1e-30)
        rel = float((y4.double() - ref.double()).norm() / denom)
        assert rel < 1e-3, f"{name} M={m} midH={mid_hadamard}: rel_l2={rel}"

    # 3. 100% cache hit (all -1 miss_ids) fast path + 1-2 miss experts
    x8 = torch.randn(8, h, generator=gen).bfloat16()
    all_hit_ids = torch.full((8, k), -1, dtype=torch.int32)
    all_hit_w = torch.full((8, k), float("nan"), dtype=torch.float32)
    y_zero = eng4.forward(x8, all_hit_ids, all_hit_w)
    assert y_zero.count_nonzero() == 0 and torch.isfinite(y_zero).all()

    one_miss_ids = torch.full((8, k), -1, dtype=torch.int32)
    one_miss_w = torch.zeros((8, k), dtype=torch.float32)
    one_miss_ids[3, 2] = 2
    one_miss_w[3, 2] = 0.75
    y_one = eng4.forward(x8, one_miss_ids, one_miss_w)
    ref_one = reference_moe(
        x8, one_miss_ids, one_miss_w, decoded, limit=limit, gate_up_interleaved=interleaved, mid_hadamard=mid_hadamard
    )
    rel_one = float((y_one.double() - ref_one.double()).norm() / ref_one.double().norm().clamp_min(1e-30))
    assert rel_one < 1e-3, (name, mid_hadamard, rel_one)
    assert y_one[0].count_nonzero() == 0 and y_one[7].count_nonzero() == 0
    print(f"PASS {name} ({h},{i}) E={e_total} K={k} clip={limit} interleaved={interleaved} midH={mid_hadamard} CPU multi-M & partial-route parity", flush=True)

    # 4. NPU 1C2V int4_g32_a8 verification directly from copy_expert_packed_npu!
    if test_npu:
        import torch_npu  # noqa: F401
        from sglang.srt.hardware_backend.npu.dsv41.kernels.ops import int4_g32_a8

        layout = eng4.packed_layout()
        buf = torch.empty(sum(layout), dtype=torch.uint8)
        eng4.copy_expert_packed_npu(0, buf)
        wc, wf, wu, dc, df, du = buf.split(layout)
        gate_up_w = (wc[None].npu(), wf[None].npu(), wu.view(torch.float32)[None].npu())
        down_w = (dc[None].npu(), df[None].npu(), du.view(torch.float32)[None].npu())

        for m in (1, 6, 16):
            x = torch.randn(m, h, generator=gen).bfloat16()
            ids = torch.zeros((m, 1), dtype=torch.int32)
            rw = torch.ones((m, 1), dtype=torch.float32)
            y_cpu = eng4.forward(x, ids, rw)

            q_in, s_in = quantize_hadamard(x, False, 32)
            q_in_npu = q_in.to(torch.int8).npu()
            s_in_npu = s_in.squeeze(1).to(torch.float32).npu()
            route = torch.tensor([1, m, 0, 1, 0, 0, m, 0], dtype=torch.int32).npu()

            gu_out = torch.empty((m, 2 * i), dtype=torch.bfloat16, device="npu")
            int4_g32_a8.bind(q_in_npu, gate_up_w, s_in_npu, route, out=gu_out)()

            g_part = gu_out[:, :i].float()
            u_part = gu_out[:, i:].float()
            if math.isfinite(limit) and limit > 0.0:
                g_part = g_part.clamp(max=limit)
                u_part = u_part.clamp(-limit, limit)
            mid_bf16 = (torch.nn.functional.silu(g_part) * u_part).bfloat16().cpu()
            q_mid, s_mid = quantize_hadamard(mid_bf16, interleaved, mid_hadamard)
            q_mid_npu = q_mid.to(torch.int8).npu()
            s_mid_npu = s_mid.squeeze(1).to(torch.float32).npu()

            y_npu = torch.empty((m, h), dtype=torch.bfloat16, device="npu")
            int4_g32_a8.bind(q_mid_npu, down_w, s_mid_npu, route, out=y_npu)()
            torch.npu.synchronize()

            diff = (y_cpu.double() - y_npu.cpu().double())
            rel = float(diff.norm() / y_npu.cpu().double().norm().clamp_min(1e-30))
            assert rel < 1e-3, f"{name} NPU int4_g32_a8 M={m} midH={mid_hadamard}: rel_l2={rel}"
        print(f"PASS {name} ({h},{i}) midH={mid_hadamard} copy_expert_packed_npu -> NPU int4_g32_a8 parity (rel_l2 < 1e-3)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--npu", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.ops.load_library(str(args.library.resolve()))
    if args.npu:
        import torch_npu  # noqa: F401
        torch.npu.set_device(0)

    check_validation()
    # Edge stripe geometries (CPU + CubeExport bit-exact)
    check_geometry("edge-stripe128", 8, 256, 512, 4, 10.0, True, 32, test_npu=False)
    check_geometry("edge-stripe128-h128", 8, 256, 512, 4, 10.0, True, 128, test_npu=False)
    check_geometry("edge-stripe64", 8, 320, 192, 4, 0.0, False, 32, test_npu=False)

    # All three thesis target model geometries covering mid_hadamard=32 AND mid_hadamard=128!
    check_geometry("Qwen4-35B-A3B-interleaved-h32", 256, 2048, 512, 8, float("inf"), True, 32, test_npu=args.npu)
    check_geometry("Qwen4-35B-A3B-interleaved-h128", 256, 2048, 512, 8, float("inf"), True, 128, test_npu=args.npu)
    check_geometry("Qwen4-35B-A3B-natural-zero-h128", 256, 2048, 512, 8, 0.0, False, 128, test_npu=args.npu)
    check_geometry("Qwen3.8-Flash-Next-h32", 512, 2560, 640, 10, float("inf"), False, 32, test_npu=args.npu)
    check_geometry("Qwen3.8-Flash-Next-h128", 512, 2560, 640, 10, float("inf"), False, 128, test_npu=args.npu)
    check_geometry("DeepSeek-V4.1-Flash-h32", 384, 5120, 2304, 6, 10.0, True, 32, test_npu=args.npu)
    print("ALL MULTI-GEOMETRY TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
