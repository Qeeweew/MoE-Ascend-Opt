"""Independent routed MoE reference, NUMA shards, TP shards and process TP.

MAX_JOBS=2 python Int8-gemm/test/test_mxfp4_moe.py [--library path.so] [--distributed]
"""
import argparse
import os
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.cpp_extension import load


def load_library(path=None):
    if path:
        # The complete package links against libtorch_npu.
        if "nanovllm_ext" in str(path):
            import torch_npu  # noqa: F401
        torch.ops.load_library(str(Path(path).resolve()))
        return str(Path(path).resolve())
    root = Path(__file__).resolve().parents[1]
    return load(name="mxfp4_moe_cpu_test", sources=[str(root / x) for x in
        ("mxfp4_gemm.cpp", "mxfp4_moe.cpp", "mxfp4_moe_torch.cpp")],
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


def make_engine(weights, h, i, tp=1, rank=0, nodes=(0,), bf16=True, threads=2, limit=10.):
    op = torch.classes.nanovllm.MXFP4MoE(len(weights), h, i, rank, tp, list(nodes), threads, limit, bf16)
    local = i // tp
    for e, tensors in enumerate(weights):
        sliced = []
        for projection, (w, s) in enumerate(zip(tensors[0::2], tensors[1::2])):
            start = rank * local
            if projection < 2:
                sliced += [w[start:start + local].contiguous(), s[start:start + local].contiguous()]
            else:
                sliced += [w[:, start // 2:(start + local) // 2].contiguous(),
                           s[:, start // 32:(start + local) // 32].contiguous()]
        op.load_expert(e, *sliced)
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


def distributed_worker(rank, world, library, init_file):
    torch.set_num_threads(1)
    load_library(library)
    dist.init_process_group("gloo", init_method="file://" + init_file, rank=rank, world_size=world)
    weights = make_weights()
    op = make_engine(weights, 128, 256, world, rank, nodes=(rank,), threads=2)
    rng = torch.Generator().manual_seed(657)
    for m in (1, 7, 33):
        x = torch.randn(m, 128, generator=rng)
        ids = torch.randint(0, 7, (m, 3), dtype=torch.int32, generator=rng)
        routing = torch.rand(m, 3, generator=rng)
        result = op.forward(x, ids, routing)
        dist.all_reduce(result)
        compare(result, reference(x, ids, routing, weights), f"process TP={world} rank={rank} M={m}")
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--distributed", action="store_true")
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
        for m in (0, 1, 2, 4, 7, 8, 17, 64, 257, 2051):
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
        result = torch.zeros_like(x)
        for rank in range(tp):
            result += make_engine(weights, 128, 256, tp, rank).forward(x, ids, routing)
        compare(result, expected, f"TP={tp}")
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
    empty = torch.classes.nanovllm.MXFP4MoE(7, 128, 256, 0, 1, [0], 2, 10., True)
    try:
        empty.forward(torch.zeros(1, 128), torch.zeros(1, 1, dtype=torch.int32), torch.ones(1, 1))
    except (RuntimeError, ValueError):
        pass
    else:
        raise AssertionError("unloaded expert accepted")
    assert op.packed_bytes() == 7 * 3 * 128 * 256 * 18 // 32
    if args.distributed:
        with tempfile.TemporaryDirectory(prefix="mxfp4-tp-") as directory:
            mp.spawn(distributed_worker, args=(2, library, directory + "/init"), nprocs=2, join=True)
    print(f"PASS {cases} MoE cases + clamps/padding/duplicate routes/errors, TP=1/2/4/8, NUMA=1/3" + (", process TP=2" if args.distributed else ""))


if __name__ == "__main__":
    main()
