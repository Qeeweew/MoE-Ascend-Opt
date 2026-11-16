"""Independent routed MoE reference and CPU-internal NUMA TP.

MAX_JOBS=2 python cpu_moe/tests/test_mxfp4_moe.py [--library path.so]
"""
import argparse
import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


def load_library(path=None):
    if path:
        path = Path(path).resolve()
        # The CPU-only extension must also run without Torch-NPU installed.
        if b"libtorch_npu.so" in path.read_bytes():
            import torch_npu  # noqa: F401
        torch.ops.load_library(str(path))
        return str(Path(path).resolve())
    root = Path(__file__).resolve().parents[1]
    return load(name="mxfp4_moe_cpu_test", sources=[str(root / "src" / x) for x in
        ("core/mxfp4_gemm.cpp", "core/mxfp4_moe.cpp", "bindings/mxfp4_moe_torch.cpp")],
        extra_include_paths=[str(root / "src/core")],
        extra_cflags=["-O3", "-std=c++17", "-march=armv8.2-a+dotprod+fp16", "-pthread"],
        extra_ldflags=["-lnuma", "-pthread"], is_python_module=False)


def make_weights(e=7, h=128, i=256, seed=123):
    rng = torch.Generator().manual_seed(seed)
    result = []
    for _ in range(e):
        expert = []
        for n, k in [(i, h), (i, h), (h, i)]:
            expert += [torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=rng),
                       torch.randint(118, 124, (n, k // 32), dtype=torch.uint8, generator=rng)]
        result.append(expert)
    return result


def make_engine(weights, h, i, tp=4, nodes=(), bf16=True, threads=2, limit=10.):
    op = torch.classes.nanovllm.MXFP4MoE(len(weights), h, i, tp, list(nodes), threads, limit, bf16)
    for e, tensors in enumerate(weights):
        op.load_expert(e, *tensors)
    return op


def dequant(w, s):
    lut = torch.tensor([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=torch.float64)
    code = torch.stack((w & 15, w >> 4), -1).flatten(1)
    return (lut[code.long()].reshape(*s.shape, 32) * torch.exp2(s.double() - 128).unsqueeze(-1)).flatten(1)


def q8(x):
    block = x.float().reshape(x.shape[0], -1, 32)
    scale = block.abs().amax(-1, keepdim=True) / 127
    inverse = torch.where(scale != 0, scale.reciprocal(), 0)
    return (torch.round(block * inverse).clamp(-127, 127).double() * scale.double()).flatten(1)


def reference(x, ids, routing, weights, bf16=True, limit=10.):
    qx = q8(x)
    out = torch.zeros_like(x, dtype=torch.float64)
    for e, tensors in enumerate(weights):
        rows, slots = torch.where(ids == e)
        if not rows.numel():
            continue
        gate_w, up_w, down_w = [dequant(w, s) for w, s in zip(tensors[0::2], tensors[1::2])]
        gate, up = (qx[rows] @ gate_w.T).float(), (qx[rows] @ up_w.T).float()
        if bf16:
            gate, up = gate.bfloat16().float(), up.bfloat16().float()
        if limit > 0:
            gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
        hidden = torch.nn.functional.silu(gate) * up
        if bf16:
            hidden = hidden.bfloat16().float()
        value = (q8(hidden) @ down_w.T) * routing[rows, slots, None].double()
        out.index_add_(0, rows, value)
    return out


def compare(actual, expected, name):
    delta = (actual.double() - expected).abs()
    relative = float(torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(expected).clamp_min(1e-30))
    maximum = float(delta.max()) if delta.numel() else 0
    # BF16 handoffs can straddle a tie when GEMM accumulation differs by an ULP.
    assert relative < 0.006 and maximum < 0.002 + 0.02 * float(expected.abs().max()), (name, relative, maximum)
    return relative


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path)
    args = parser.parse_args()
    os.environ.setdefault("NANOVLLM_TP_THREADS_PER_NODE", "2")
    torch.set_num_threads(1)
    library = load_library(args.library)
    weights = make_weights()
    rng = torch.Generator().manual_seed(697)
    cases = 0
    for bf16 in (False, True):
        single = make_engine(weights, 128, 256, bf16=bf16)
        numa = make_engine(weights, 128, 256, nodes=(0, 1, 2), bf16=bf16)
        for m in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 64, 257, 2051):
            x = torch.randn(m, 128, generator=rng)
            ids = torch.randint(0, 7, (m, 3), dtype=torch.int32, generator=rng)
            routing = torch.rand(m, 3, generator=rng)
            if m:
                ids[-1] = -1  # All padding, weights need not be finite there.
                routing[-1] = float("nan")
            expected = reference(x, ids, routing, weights) if m else x.double()
            if not bf16 and m:
                expected = reference(x, ids, routing, weights, bf16=False)
            for op in (single, numa):
                actual = op.forward(x, ids, routing)
                if m:
                    compare(actual, expected, f"M={m} bf16={bf16}")
                else:
                    assert actual.shape == (0, 128)
                assert torch.equal(actual, op.forward(x, ids, routing)), "nondeterministic forward"
                cases += 1
    x = torch.randn(17, 128, generator=rng)
    ids = torch.randint(0, 7, (17, 6), dtype=torch.int32, generator=rng)
    routing = torch.rand(17, 6, generator=rng)
    expected = reference(x, ids, routing, weights)
    for tp in (1, 2, 4, 8):
        result = make_engine(weights, 128, 256, tp=tp).forward(x, ids, routing)
        compare(result, expected, f"TP={tp}")
        cases += 1
    # DSpark-like verification: six distinct token inputs, six distinct
    # experts per token, with controlled overlap across the six tokens.
    shared_weights = make_weights(e=36, h=64, i=256)
    shared = make_engine(shared_weights, 64, 256, nodes=(0, 1, 2))
    block_x = torch.randn(6, 64, generator=rng).bfloat16()
    block_routing = torch.rand(6, 6, generator=rng)
    for unique in (36, 18, 12, 9, 6):
        block_ids = (torch.arange(36).reshape(6, 6) % unique).int()
        grouped = shared.forward(block_x, block_ids, block_routing)
        separate = torch.cat([shared.forward(block_x[r:r+1], block_ids[r:r+1], block_routing[r:r+1]) for r in range(6)])
        expected = reference(block_x.float(), block_ids, block_routing, shared_weights)
        compare(grouped, expected, f"DSpark M=6 unique_experts={unique}")
        compare(separate, expected, f"DSpark token-wise unique_experts={unique}")
        cases += 1
    # Equal unique-expert counts do not imply equal worker costs. Exercise
    # mixed MR=1/3/4/5/6 tiles, with distinct top-k entries within each token.
    mixed_ids = torch.tensor([
        [0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 6, 7],
        [0, 1, 2, 3, 8, 9], [0, 1, 2, 10, 11, 12],
        [0, 1, 13, 14, 15, 16], [0, 17, 18, 19, 20, 21],
    ], dtype=torch.int32)
    mixed = shared.forward(block_x, mixed_ids, block_routing)
    compare(mixed, reference(block_x.float(), mixed_ids, block_routing, shared_weights),
            "DSpark mixed expert rows 6/5/4/3/18x1")
    assert torch.equal(mixed, shared.forward(block_x, mixed_ids, block_routing))
    cases += 1
    # Deliberately hit both clamps and keep a large negative gate unclamped.
    clamp_weights = make_weights(e=2, h=64, i=64)
    for expert in clamp_weights:
        expert[0].fill_(0x77); expert[1].fill_(127)
        expert[2].fill_(0xff); expert[3].fill_(127)
    x = torch.ones(3, 64) * 2
    ids = torch.tensor([[0, 1], [1, 1], [-1, -1]], dtype=torch.int32)
    routing = torch.tensor([[.3, .7], [.2, .8], [0., 0.]])
    compare(make_engine(clamp_weights, 64, 64).forward(x, ids, routing), reference(x, ids, routing, clamp_weights), "clamp/duplicate/mask")
    op = make_engine(weights, 128, 256)
    for bad in (-2, 7):
        try:
            op.forward(torch.zeros(1, 128), torch.tensor([[bad]], dtype=torch.int32), torch.ones(1, 1))
        except (RuntimeError, ValueError):
            pass
        else:
            raise AssertionError("invalid expert accepted")
    try:
        op.forward(torch.zeros(1, 128), torch.zeros(1, 1, dtype=torch.int32), torch.full((1, 1), float("nan")))
    except (RuntimeError, ValueError):
        pass
    else:
        raise AssertionError("active NaN routing coefficient accepted")
    empty = torch.classes.nanovllm.MXFP4MoE(7, 128, 256, 1, [0], 2, 10., True)
    try:
        empty.forward(torch.zeros(1, 128), torch.zeros(1, 1, dtype=torch.int32), torch.ones(1, 1))
    except (RuntimeError, ValueError):
        pass
    else:
        raise AssertionError("unloaded expert accepted")
    assert op.packed_bytes() == 7 * 3 * 128 * 256 * 17 // 32
    print(f"PASS {cases} MoE cases + clamps/padding/duplicate routes/errors, CPU TP=1/2/4/8, NUMA=1/3, CPU-only reduction")


if __name__ == "__main__":
    main()
