"""Hardware verification suite on Ascend 910B (NPU 2) for the unified G32 cache runtime.

Covers:
  1. Fixed-address UnifiedG32ExpertPool, async spare-slot upload, stream-ordered
     slot_table publication, and zero-recapture NPUGraph replay across multiple
     live evictions/promotions + automatic CostAwareEMALFUController loop.
  2. Streaming Prefill Co-Residency using real DeepSeek-V4.1-Flash-1017-quarot-int4-g32
     layer-0 experts (H=5120, I=2304): resident PCIe skip (0 redundant H2D),
     zero-PCIe HBM->HBM warm-start promotion into Decode cache, and numerical parity
     vs 100% CPU QuaRotG32MoE.
  3. Qwen4 geometries (H=2048, I=512 unclipped; H=2048, I=640 non-256 unclipped)
     across G32PrefillOps, StreamedMoE Co-Residency, and HybridG32Executor (eager & Graph).
  4. Multi-model SGLang plugin CLI/env config & Qwen4 Qwen2MoeSparseMoeBlock offload forward.
  5. Policy simulation comparison (cost_aware vs ema_lfu vs static vs prefill_warmstart).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu  # noqa: F401
import nanovllm_ext  # noqa: F401
from safetensors import safe_open

from moe_ascend_npu.offload.bridge import CPUBridge
from moe_ascend_npu.offload.expert_cache import (
    CacheTelemetry,
    CostAwareEMALFUController,
    SwapPlan,
    UnifiedCacheConfig,
    UnifiedG32ExpertPool,
    g32_packed_layout,
    g32_slot_bytes,
    reset_unified_cache_manager,
)
from moe_ascend_npu.offload.hybrid_executor import HybridG32Executor
from moe_ascend_npu.offload.prefill import StreamedMoE


# ---------------------------------------------------------------------------
# Helpers: relaxed G32 packing (supports I%64==0, e.g., I=512, 640, 2304)
# and independent FP64 Sylvester H32 reference (supports clipped & unclipped)
# ---------------------------------------------------------------------------

def pack_g32_relaxed(codes: torch.Tensor, metadata: torch.Tensor):
    """Exact SGLang Option A 1C2V int4_g32_a8 packing supporting depth%32==0 and width%64==0."""
    width, packed = codes.shape
    depth = 2 * packed
    if (
        codes.device.type != "cpu"
        or metadata.device.type != "cpu"
        or codes.dtype != torch.uint8
        or metadata.dtype != torch.uint8
        or depth < 256
        or depth % 32 != 0
        or width % 64 != 0
        or metadata.shape != (width, depth // 32 + 4)
    ):
        raise ValueError(f"invalid G32 tensor shape codes={tuple(codes.shape)} meta={tuple(metadata.shape)}")
    stripe = next(
        size
        for size in range(128 if depth < width else 256, 0, -64)
        if width % size == 0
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
    if not np.all(np.isfinite(channel) & (channel != 0)):
        raise ValueError("invalid INT4 channel scale")
    return tuple(torch.from_numpy(v.reshape(-1)) for v in (slab, factors, channel))


def _unpack_int4(raw: torch.Tensor) -> torch.Tensor:
    v = torch.stack((raw & 15, raw >> 4), -1).flatten(1).int()
    return (v ^ 8) - 8


def decode_g32_expert(parts):
    result = []
    for w, s in zip(parts[::2], parts[1::2]):
        unit = s[:, -4:].contiguous().view(torch.float32).flatten()
        factor = s[:, :-4].contiguous().view(torch.int8).int()
        values = (_unpack_int4(w).reshape(*factor.shape, 32) * factor[:, :, None]).flatten(1)
        result.append((values.to(torch.float64), unit))
    return result


def sylvester_h32_quantize(x: torch.Tensor, interleaved: bool, hadamard_size: int = 32):
    if interleaved:
        x = x.reshape(-1, 32, 8).transpose(1, 2).reshape_as(x)
    signs = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64)
    mat = signs
    n = 2
    while n < hadamard_size:
        mat = torch.kron(mat, signs)
        n *= 2
    y = (x.double().reshape(-1, hadamard_size) @ mat).reshape_as(x).float()
    peak = y.abs().amax(1, keepdim=True)
    scale = torch.where(peak > 0, peak / 127.0, 1.0)
    return torch.round(y * scale.reciprocal()).double(), scale


def reference_g32_moe(
    x: torch.Tensor,
    ids: torch.Tensor,
    routing: torch.Tensor,
    decoded_weights,
    *,
    limit: float,
    interleaved: bool,
    mid_hadamard: int = 32,
    fp32_mid: bool = False,
) -> torch.Tensor:
    def _proj(act, weight):
        codes, scale = act
        w, unit = weight
        return (((codes @ w.T).float() * unit) * scale).bfloat16().float()

    q, d = sylvester_h32_quantize(x, False, 32)
    out = torch.zeros_like(x, dtype=torch.float32)
    for e, (gate, up, down) in enumerate(decoded_weights):
        rows, slots = torch.where(ids == e)
        if not len(rows):
            continue
        src = q[rows], d[rows]
        a = _proj(src, gate)
        b = _proj(src, up)
        if limit > 0.0:
            a = a.clamp(max=limit)
            b = b.clamp(-limit, limit)
        mid = F.silu(a) * b
        if not fp32_mid:
            mid = mid.bfloat16()
        val = _proj(sylvester_h32_quantize(mid, interleaved, mid_hadamard), down)
        out.index_add_(0, rows, val * routing[rows, slots, None])
    return out


def make_synthetic_g32_experts(num_experts: int, h: int, i: int, seed: int = 31):
    gen = torch.Generator().manual_seed(seed)
    experts = []
    for _ in range(num_experts):
        parts = []
        for n, k in ((i, h), (i, h), (h, i)):
            w = torch.randint(256, (n, k // 2), dtype=torch.uint8, generator=gen)
            idx = torch.randint(31, (n, k // 32), generator=gen)
            factors = torch.where(idx < 15, idx - 15, idx - 14).to(torch.int8).view(torch.uint8)
            signs = torch.where(torch.arange(n) % 2 == 0, 1.0, -1.0)
            unit = (torch.linspace(0.0011, 0.0021, n) * signs).view(torch.uint8).reshape(n, 4)
            parts.extend((w, torch.cat((factors, unit), 1).contiguous()))
        experts.append(parts)
    return experts


def load_real_dsv41_g32_experts(model_dir: Path, count: int = 4, layer: int = 0):
    cfg = json.loads((model_dir / "config.json").read_text())["text_config"]
    assert cfg["dsv41_target_moe_format"] == "quarot_h32_int4_g32_v1"
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    experts = []
    for e in range(count):
        parts = []
        for proj in ("w1", "w3", "w2"):
            for kind in ("weight", "scale"):
                name = f"layers.{layer}.ffn.experts.{e}.{proj}.{kind}"
                with safe_open(model_dir / index[name], framework="pt") as f:
                    parts.append(f.get_tensor(name).view(torch.uint8).contiguous())
        experts.append(parts)
    return experts, int(cfg["hidden_size"]), int(cfg["moe_intermediate_size"]), float(cfg["swiglu_limit"])


class SpyExportEngine:
    """Wraps a real QuaRotG32MoE handle to count exact CPU->NPU packed exports."""

    def __init__(self, inner):
        self.inner = inner
        self.export_calls = 0
        self.exported_experts: list[int] = []

    def copy_expert_packed_npu(self, expert: int, dst: torch.Tensor):
        self.export_calls += 1
        self.exported_experts.append(int(expert))
        return self.inner.copy_expert_packed_npu(expert, dst)

    def __getattr__(self, name):
        return getattr(self.inner, name)


class MockPackedG32Engine:
    """Pure-Python/NumPy G32 engine supporting I%64==0 (e.g. I=640) and unclipped SwiGLU
    before Subagent 2's updated cpu_moe binary is merged."""

    def __init__(self, experts, h: int, i: int, limit: float, *, mid_hadamard: int = 32):
        self.h, self.i, self.limit = h, i, float(limit)
        self._mid_hadamard = int(mid_hadamard)
        self.interleaved = (i % 256 == 0)
        self.layout = list(g32_packed_layout(h, i))
        self.decoded = [decode_g32_expert(p) for p in experts]
        self.packed = []
        for w1, s1, w3, s3, w2, s2 in experts:
            p13 = pack_g32_relaxed(torch.cat((w1, w3)), torch.cat((s1, s3)))
            p2 = pack_g32_relaxed(w2, s2)
            self.packed.append(torch.cat([t.view(torch.uint8).flatten() for t in (*p13, *p2)]))
        self.export_calls = 0

    def mid_hadamard(self):
        return self._mid_hadamard

    def weight_format(self):
        return "quarot_g32"

    def packed_npu_abi(self):
        return 1

    def packed_layout(self):
        return list(self.layout)

    def copy_expert_packed_npu(self, expert: int, dst: torch.Tensor):
        self.export_calls += 1
        dst.copy_(self.packed[int(expert)])

    def forward(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return reference_g32_moe(
            x.cpu(),
            ids.cpu(),
            weights.cpu(),
            self.decoded,
            limit=self.limit,
            interleaved=self.interleaved,
            mid_hadamard=self._mid_hadamard,
            fp32_mid=self.interleaved,
        )


class MockCPUBridge:
    """Drop-in Graph-safe mock bridge for testing I=640 unclipped all-hit paths on NPU 2."""

    def __init__(self, engine: MockPackedG32Engine):
        self.engine = engine

    def start(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor):
        if torch.npu.is_current_stream_capturing():
            # Inside graph capture for 100%-hit verification, return fixed zero tensor
            return (torch.zeros_like(x), x.dtype)
        return (x, ids, weights)

    def finish(self, ticket):
        if len(ticket) == 2:
            return ticket[0]
        x, ids, weights = ticket
        out = self.engine.forward(x, ids, weights).to(device=x.device, dtype=x.dtype)
        return out


def rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    a = actual.detach().cpu().double()
    b = expected.detach().cpu().double()
    return float((a - b).norm() / b.norm().clamp_min(1e-20))


# ---------------------------------------------------------------------------
# Test 1: Fixed-address pool, async spare-slot replacement, zero-recapture NPUGraph
# ---------------------------------------------------------------------------

def test_fixed_pool_async_replacement_and_graph_replay():
    print("\n[Test 1] Fixed-address UnifiedG32ExpertPool + Zero-Recapture NPUGraph Replay...", flush=True)
    H, I, E, L = 256, 512, 4, 2
    experts_l0 = make_synthetic_g32_experts(E, H, I, seed=101)
    experts_l1 = make_synthetic_g32_experts(E, H, I, seed=202)
    engines = []
    for ex_list in (experts_l0, experts_l1):
        eng = torch.classes.nanovllm.QuaRotG32MoE(E, H, I, 2, [], 2, 10.0)
        for e, parts in enumerate(ex_list):
            eng.load_expert(e, *parts)
        engines.append(eng)

    cfg = UnifiedCacheConfig(
        active_slots=3,
        spare_slots=2,
        policy="cost_aware",
        update_interval=2,
        warmup_steps=1,
        max_swaps_per_window=2,
        hysteresis_margin=0.05,
        evict_cooldown_windows=1,
        promote_cooldown_windows=0,
        adaptive_interval=False,
    )
    pool = UnifiedG32ExpertPool(H, I, cfg, device="npu:0", topk=2)
    telemetry_events: list[CacheTelemetry] = []
    pool.register_telemetry_callback(telemetry_events.append)
    pool.register_layer(0, engines[0], E)
    pool.register_layer(1, engines[1], E)
    # Seed deterministically with (0,0)->slot 0, (0,1)->slot 1, (1,0)->slot 2; spare slots = [3, 4]
    pool.initialize(seed_uniform=False, seed_owners=[(0, 0), (0, 1), (1, 0)])

    slot_table_ptr = pool.slot_table.data_ptr()
    hist_ptr = pool.route_histogram.data_ptr()
    assert pool.slot_table.shape == (L, E)
    assert pool.route_histogram.shape == (L, E + 2)
    assert list(pool.controller.free_slots) == [3, 4]

    bridges = [CPUBridge(eng) for eng in engines]
    executors = [HybridG32Executor(pool, lid, bridges[lid], limit=10.0) for lid in range(L)]

    M, K = 5, 2
    stream = torch.npu.Stream()
    gen = torch.Generator().manual_seed(777)
    x_cpu = torch.randn(M, H, generator=gen).bfloat16()
    ids0_cpu = torch.tensor([[0, 2], [1, 3], [2, 3], [0, 1], [3, -1]], dtype=torch.int32)
    ids1_cpu = torch.tensor([[0, 1], [2, 3], [0, 3], [1, 2], [-1, -1]], dtype=torch.int32)
    w_cpu = torch.full((M, K), 0.5, dtype=torch.float32)
    w_cpu[-1, -1] = float("nan")  # padded slot must never contaminate output!

    x_dev = x_cpu.npu()
    ids0_dev = ids0_cpu.npu()
    ids1_dev = ids1_cpu.npu()
    w_dev = w_cpu.npu()

    # Exact 100% CPU references
    ref0 = engines[0].forward(x_cpu, ids0_cpu, w_cpu).bfloat16()
    ref1 = engines[1].forward(x_cpu, ids1_cpu, w_cpu).bfloat16()

    with torch.npu.stream(stream):
        for ex in executors:
            ex.prepare(M, K, torch.bfloat16)
        # Warmup eager once (also initializes CPUBridge callback contexts)
        pool.before_replay(stream=stream)
        y0_w = executors[0](x_dev, ids0_dev, w_dev, track=False)
        y1_w = executors[1](x_dev, ids1_dev, w_dev, track=False)
    stream.synchronize()
    assert rel_l2(y0_w, ref0) < 0.01, rel_l2(y0_w, ref0)
    assert rel_l2(y1_w, ref1) < 0.01, rel_l2(y1_w, ref1)

    # Capture ONE NPUGraph covering BOTH layers!
    pool.route_histogram.zero_()
    pool._prev_hist.fill(0)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        out0 = executors[0](x_dev, ids0_dev, w_dev, track=True)
        out1 = executors[1](x_dev, ids1_dev, w_dev, track=True)
    stream.synchronize()

    # Replay 1: initial seed (L0 has {0,1} -> 4/9 hits; L1 has {0} -> 2/8 hits)
    pool.route_histogram.zero_()
    pool._prev_hist.fill(0)
    pool.before_replay(stream=stream)
    graph.replay()
    pool.record_use(stream=stream)
    stream.synchronize()
    e0 = rel_l2(out0, ref0)
    e1 = rel_l2(out1, ref1)
    h0 = pool.route_histogram[0].cpu().tolist()
    h1 = pool.route_histogram[1].cpu().tolist()
    assert e0 < 0.01 and e1 < 0.01, (e0, e1)
    assert sum(h0[:E]) == 9 and h0[E:] == [5, 4], f"unexpected L0 hist: {h0}"
    assert sum(h1[:E]) == 8 and h1[E:] == [5, 2], f"unexpected L1 hist: {h1}"
    print(f"  Replay 1 (initial partial hit): L0 rel_l2={e0:.6g} hist_tail={h0[E:]}, L1 rel_l2={e1:.6g} hist_tail={h1[E:]}")

    # Replay 2: Live async spare-slot swap WITHOUT Graph recapture!
    # Promote (0, 2) -> spare slot 3 (evicting (0, 0) from slot 0)
    # Promote (0, 3) -> spare slot 4 (evicting (1, 0) from slot 2)
    plan = [
        SwapPlan(incoming=(0, 2), victim=(0, 0), dst_slot=pool.controller.free_slots.popleft(),
                 old_slot=pool.controller.owner_slot[(0, 0)], generation=pool.controller.generation),
        SwapPlan(incoming=(0, 3), victim=(1, 0), dst_slot=pool.controller.free_slots.popleft(),
                 old_slot=pool.controller.owner_slot[(1, 0)], generation=pool.controller.generation),
    ]
    pool.schedule_swaps(plan, synchronous=True, stream=stream)
    assert pool.slot_table.data_ptr() == slot_table_ptr, "slot_table address changed!"
    assert pool.route_histogram.data_ptr() == hist_ptr, "histogram address changed!"
    # Clobber old slots 0 & 2 to prove the replayed Graph reads the NEW spare slots 3 & 4!
    with torch.npu.stream(stream):
        pool.before_replay(stream=stream)
        for old_s in (0, 2):
            pool.w13_codes[old_s].zero_()
            pool.w2_codes[old_s].zero_()
    pool.route_histogram.zero_()
    pool._prev_hist.fill(0)
    pool.before_replay(stream=stream)
    graph.replay()
    pool.record_use(stream=stream)
    stream.synchronize()
    # Now L0 has {1, 2, 3} -> 7/9 hits; L1 has {} -> 0/8 hits (100% miss!)
    e0 = rel_l2(out0, ref0)
    e1 = rel_l2(out1, ref1)
    h0 = pool.route_histogram[0].cpu().tolist()
    h1 = pool.route_histogram[1].cpu().tolist()
    assert e0 < 0.01 and e1 < 0.01, (e0, e1)
    assert sum(h0[:E]) == 9 and h0[E:] == [5, 7], f"expected 7/9 hits on L0 after live swap, got {h0}"
    assert sum(h1[:E]) == 8 and h1[E:] == [5, 0], f"expected 0/8 hits (all-miss) on L1 after eviction, got {h1}"
    # Verify retired slots 0 and 2 were reclaimed into free_slots
    pool.before_step(stream=stream)
    assert sorted(pool.controller.free_slots) == [0, 2], f"retired slots not reclaimed: {pool.controller.free_slots}"
    print(f"  Replay 2 (post-eviction/promotion, old slots zeroed, 0 recapture): L0 rel_l2={e0:.6g} ({h0[E:]}), L1 rel_l2={e1:.6g} ({h1[E:]})")

    # Replay 3: Drive automatic zero-sync before_step() controller loop across domain shift!
    # Shift routing so Layer 0 only uses expert 0 and Layer 1 uses experts 2, 3 (currently all miss!)
    ids0_shift = torch.zeros((M, K), dtype=torch.int32)
    ids1_shift = torch.tensor([[2, 3]] * M, dtype=torch.int32)
    ids0_dev.copy_(ids0_shift)
    ids1_dev.copy_(ids1_shift)
    w_cpu_clean = torch.full((M, K), 0.5, dtype=torch.float32)
    w_dev.copy_(w_cpu_clean)
    ref0_s = engines[0].forward(x_cpu, ids0_shift, w_cpu_clean).bfloat16()
    ref1_s = engines[1].forward(x_cpu, ids1_shift, w_cpu_clean).bfloat16()

    for step in range(12):
        pool.before_step(stream=stream)
        pool.before_replay(stream=stream)
        graph.replay()
        pool.record_use(stream=stream)
        stream.synchronize()
        assert rel_l2(out0, ref0_s) < 0.01
        assert rel_l2(out1, ref1_s) < 0.01
    pool.flush_pending(stream=stream)
    pool.drain_histogram_now(steps_in_window=1, stream=stream)
    pool.before_replay(stream=stream)
    pool.route_histogram.zero_()
    graph.replay()
    stream.synchronize()
    h0_final = pool.route_histogram[0].cpu().tolist()
    h1_final = pool.route_histogram[1].cpu().tolist()
    final_hits = h0_final[-1] + h1_final[-1]
    final_routes = sum(h0_final[:-2]) + sum(h1_final[:-2])
    assert final_hits == final_routes == 20, f"controller failed to adapt to 100% hit on 3 hot experts: L0={h0_final}, L1={h1_final}"
    assert len(telemetry_events) > 0, "telemetry callback was not invoked!"
    assert pool.slot_table.data_ptr() == slot_table_ptr
    assert pool.route_histogram.data_ptr() == hist_ptr
    print(f"  Replay 3 (auto zero-sync CostAwareEMALFU domain shift -> 100% hit): hits={final_hits}/{final_routes}, "
          f"replacements={pool.telemetry().replacements}, callbacks={len(telemetry_events)}")
    pool.close()
    print("PASS Test 1!", flush=True)


# ---------------------------------------------------------------------------
# Test 2: Streaming Prefill Co-Residency on REAL DeepSeek-V4.1 G32 weights!
# ---------------------------------------------------------------------------

def test_streaming_prefill_coresidency_real_dsv41_weights(model_dir: Path):
    print(f"\n[Test 2] Streaming Prefill Co-Residency on REAL DeepSeek-V4.1 G32 weights ({model_dir})...", flush=True)
    E = 4
    experts, H, I, limit = load_real_dsv41_g32_experts(model_dir, count=E, layer=0)
    print(f"  Loaded {E} real layer-0 experts: H={H}, I={I}, limit={limit}, slot_bytes={g32_slot_bytes(H, I):,}")

    engine = torch.classes.nanovllm.QuaRotG32MoE(E, H, I, 4, [], 4, limit)
    for e, parts in enumerate(experts):
        engine.load_expert(e, *parts)
    spy = SpyExportEngine(engine)

    cfg = UnifiedCacheConfig(
        active_slots=2,
        spare_slots=2,
        policy="cost_aware",
        prefill_warmstart=True,
        prefill_warmstart_max_per_layer=2,
    )
    pool = UnifiedG32ExpertPool(H, I, cfg, device="npu:0", topk=2)
    pool.register_layer(0, spy, E)
    # Cold start: 0 seeded experts so Prefill warm-start populates active slots via HBM->HBM!
    pool.initialize(seed_uniform=False)
    assert len(pool.controller.owner_slot) == 0

    streamed = StreamedMoE(
        spy,
        H,
        I,
        E,
        device="npu:0",
        tile_rows=64,
        slots=2,
        limit=limit,
        topk=2,
        cache_pool=pool,
        layer_id=0,
        prefill_warmstart=True,
    )

    # Pass 1: Cold Prefill routing heavily to experts 0 and 1, lightly to 2 and 3
    M = 32
    gen = torch.Generator().manual_seed(4101)
    x_cpu = torch.randn(M, H, generator=gen).bfloat16()
    ids_p1 = torch.zeros((M, 2), dtype=torch.int32)
    ids_p1[:, 0] = 0
    ids_p1[:26, 1] = 1
    ids_p1[26:29, 1] = 2
    ids_p1[29:, 1] = 3
    w_p1 = torch.full((M, 2), 0.75, dtype=torch.float32)

    decoded_real = [decode_g32_expert(p) for p in experts]
    ref_p1_cpu = engine.forward(x_cpu, ids_p1, w_p1).bfloat16()
    ref_p1_fp32 = reference_g32_moe(x_cpu, ids_p1, w_p1, decoded_real, limit=limit, interleaved=True, fp32_mid=True).bfloat16()
    ticket1 = streamed.start(x_cpu.npu(), ids_p1.npu(), w_p1.npu())
    out_p1 = streamed.finish(ticket1)
    err_p1 = rel_l2(out_p1, ref_p1_cpu)
    err_p1_fp32 = rel_l2(out_p1, ref_p1_fp32)
    assert err_p1_fp32 < 0.002, f"Cold prefill vs exact FP32-SwiGLU failed: rel_l2={err_p1_fp32}"
    assert err_p1 < 0.01, f"Cold prefill vs CPU BF16-SwiGLU failed: rel_l2={err_p1}"
    assert ticket1.resident_skips == 0 and ticket1.streamed_experts == 4
    assert ticket1.promoted_experts == 2, f"expected 2 zero-PCIe warm-start promotions, got {ticket1.promoted_experts}"
    assert spy.export_calls == 4, f"warm-start must use 0 extra PCIe exports! got {spy.export_calls}"
    promoted_owners = sorted(pool.controller.owner_slot.keys())
    assert promoted_owners == [(0, 0), (0, 1)], f"expected hot experts (0,0),(0,1) promoted, got {promoted_owners}"
    print(f"  Pass 1 (Cold Prefill + Zero-PCIe HBM->HBM Warm-Start): rel_l2_fp32={err_p1_fp32:.6g}, rel_l2_cpu={err_p1:.6g}, "
          f"exports={spy.export_calls}, promoted={promoted_owners} (0 extra PCIe!)")

    # Immediately verify Decode Graph replay hits those warm-started experts with ZERO PCIe reloads!
    bridge = CPUBridge(engine)
    hybrid = HybridG32Executor(pool, 0, bridge, limit=limit)
    stream = torch.npu.Stream()
    x_dec = torch.randn(4, H, generator=gen).bfloat16()
    ids_dec = torch.tensor([[0, 1], [1, 0], [0, 2], [1, 3]], dtype=torch.int32)
    w_dec = torch.full((4, 2), 0.75, dtype=torch.float32)
    ref_dec = engine.forward(x_dec, ids_dec, w_dec).bfloat16()

    x_dec_dev, ids_dec_dev, w_dec_dev = x_dec.npu(), ids_dec.npu(), w_dec.npu()
    with torch.npu.stream(stream):
        hybrid.prepare(4, 2, torch.bfloat16)
        pool.before_replay(stream=stream)
        _ = hybrid(x_dec_dev, ids_dec_dev, w_dec_dev, track=False)
    stream.synchronize()

    pool.route_histogram.zero_()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g, stream=stream):
        out_dec = hybrid(x_dec_dev, ids_dec_dev, w_dec_dev, track=True)
    stream.synchronize()
    pool.route_histogram.zero_()
    pool.before_replay(stream=stream)
    g.replay()
    stream.synchronize()
    err_dec = rel_l2(out_dec, ref_dec)
    h_dec = pool.route_histogram[0].cpu().tolist()
    assert err_dec < 0.01, f"Post-warmstart decode parity failed: {err_dec}"
    assert sum(h_dec[:-2]) == 8 and h_dec[-2:] == [4, 6], f"expected 6/8 warm-start decode hits immediately, got {h_dec}"
    assert spy.export_calls == 4, "decode used extra PCIe exports!"
    print(f"  Post-Warmstart Decode NPUGraph Replay: rel_l2={err_dec:.6g}, immediate_hits={h_dec[-1]}/{h_dec[-2]} (0 extra PCIe!)")

    # Pass 2: Warm Prefill -> Resident Experts (0, 1) SKIP PCIe completely!
    ids_p2 = torch.zeros((M, 2), dtype=torch.int32)
    ids_p2[:, 0] = 0
    ids_p2[:24, 1] = 1
    ids_p2[24:, 1] = 2
    ref_p2 = engine.forward(x_cpu, ids_p2, w_p1).bfloat16()

    exports_before = spy.export_calls
    t0 = time.perf_counter()
    ticket2 = streamed.start(x_cpu.npu(), ids_p2.npu(), w_p1.npu())
    out_p2 = streamed.finish(ticket2)
    torch.npu.synchronize()
    warm_ms = (time.perf_counter() - t0) * 1e3
    err_p2 = rel_l2(out_p2, ref_p2)
    exports_delta = spy.export_calls - exports_before
    assert err_p2 < 0.01, f"Warm prefill resident-skip parity failed: rel_l2={err_p2}"
    assert ticket2.resident_skips == 2, f"expected 2 resident skips, got {ticket2.resident_skips}"
    assert ticket2.streamed_experts == 1, f"expected 1 streamed expert, got {ticket2.streamed_experts}"
    assert exports_delta == 1, f"expected only 1 PCIe export for expert 2, got {exports_delta}"
    assert ticket2.pcie_bytes_saved == 2 * g32_slot_bytes(H, I)

    # Compare latency against 0%-cached prefill of exact same 3 experts
    streamed_nocache = StreamedMoE(
        engine, H, I, E, device="npu:0", tile_rows=64, slots=2, limit=limit, topk=2
    )
    _ = streamed_nocache(x_cpu.npu(), ids_p2.npu(), w_p1.npu())  # warm
    torch.npu.synchronize()
    t0 = time.perf_counter()
    out_nc = streamed_nocache(x_cpu.npu(), ids_p2.npu(), w_p1.npu())
    torch.npu.synchronize()
    nocache_ms = (time.perf_counter() - t0) * 1e3
    assert rel_l2(out_nc, ref_p2) < 0.01
    assert rel_l2(out_p2, out_nc) == 0.0, f"resident skip must be BIT-EXACT vs streamed: {rel_l2(out_p2, out_nc)}"
    print(f"  Pass 2 (Warm Prefill Resident PCIe Skip): rel_l2={err_p2:.6g}, skipped=2/3 experts "
          f"({ticket2.pcie_bytes_saved / (1 << 20):.2f} MiB PCIe saved!), "
          f"warm={warm_ms:.2f}ms vs nocache={nocache_ms:.2f}ms")

    pool.close()
    print("PASS Test 2!", flush=True)


# ---------------------------------------------------------------------------
# Test 3: Qwen4 geometries (H=2048, I=512 unclipped & H=2048, I=640 non-256!)
# ---------------------------------------------------------------------------

def test_qwen4_geometries_i512_i640_unclipped_swiglu():
    print("\n[Test 3] Qwen4 geometries (I=512 & I=640 non-256, unclipped SwiGLU limit=0.0, midH=32 & 128)...", flush=True)
    for H, I, mid_h in ((2048, 512, 32), (2048, 512, 128), (2048, 640, 32), (2048, 640, 128)):
        E = 4
        interleaved = (I % 256 == 0)
        experts = make_synthetic_g32_experts(E, H, I, seed=300 + I + mid_h)
        mock_eng = MockPackedG32Engine(experts, H, I, limit=0.0, mid_hadamard=mid_h)
        cfg = UnifiedCacheConfig(
            active_slots=2,
            spare_slots=2,
            policy="cost_aware",
            prefill_warmstart=True,
            prefill_warmstart_max_per_layer=2,
        )
        pool = UnifiedG32ExpertPool(H, I, cfg, device="npu:0", topk=2)
        pool.register_layer(0, mock_eng, E)
        pool.initialize(seed_uniform=False)

        streamed = StreamedMoE(
            mock_eng,
            H,
            I,
            E,
            device="npu:0",
            tile_rows=32,
            slots=2,
            limit=0.0,
            mid_hadamard=mid_h,
            topk=2,
            cache_pool=pool,
            layer_id=0,
            prefill_warmstart=True,
        )
        gen = torch.Generator().manual_seed(500 + I + mid_h)
        x_cpu = torch.randn(16, H, generator=gen).bfloat16()
        ids_cpu = torch.tensor([[0, 1]] * 12 + [[2, 3]] * 4, dtype=torch.int32)
        w_cpu = torch.full((16, 2), 0.5, dtype=torch.float32)
        ref = mock_eng.forward(x_cpu, ids_cpu, w_cpu).bfloat16()

        t1 = streamed.start(x_cpu.npu(), ids_cpu.npu(), w_cpu.npu())
        out_p1 = streamed.finish(t1)
        err_p1 = rel_l2(out_p1, ref)
        assert err_p1 < 0.01, f"H={H} I={I} midH={mid_h} unclipped prefill failed: rel_l2={err_p1}"
        assert t1.promoted_experts == 2

        # Second prefill hits promoted experts 0, 1 with 0 PCIe exports!
        exports_before = mock_eng.export_calls
        t2 = streamed.start(x_cpu.npu(), ids_cpu.npu(), w_cpu.npu())
        out_p2 = streamed.finish(t2)
        err_p2 = rel_l2(out_p2, ref)
        assert err_p2 < 0.01 and t2.resident_skips == 2 and (mock_eng.export_calls - exports_before) == 2

        # Verify HybridG32Executor in BOTH eager (partial hit + aux_stream shared_fn) AND NPUGraph (100% hit)
        bridge = MockCPUBridge(mock_eng)
        hybrid = HybridG32Executor(pool, 0, bridge, limit=0.0, mid_hadamard=mid_h, use_aux_stream=True)
        shared_bias = torch.randn(H, H, generator=gen).bfloat16().npu() * 0.01
        shared_fn = lambda inp, _q: inp @ shared_bias

        out_hyb = hybrid(x_cpu.npu(), ids_cpu.npu(), w_cpu.npu(), shared_fn=shared_fn)
        ref_with_shared = ref + (x_cpu.npu() @ shared_bias).cpu()
        err_hyb = rel_l2(out_hyb, ref_with_shared)
        assert err_hyb < 0.01, f"H={H} I={I} midH={mid_h} hybrid+aux_stream failed: rel_l2={err_hyb}"

        # NPUGraph replay for 100%-hit decode on I=512 and I=640!
        stream = torch.npu.Stream()
        ids_hit = torch.tensor([[0, 1]] * 4, dtype=torch.int32)
        x_hit = x_cpu[:4]
        w_hit = w_cpu[:4]
        ref_hit = mock_eng.forward(x_hit, ids_hit, w_hit).bfloat16()
        x_hd, ids_hd, w_hd = x_hit.npu(), ids_hit.npu(), w_hit.npu()
        with torch.npu.stream(stream):
            hybrid.prepare(4, 2, torch.bfloat16)
            pool.before_replay(stream=stream)
            _ = hybrid(x_hd, ids_hd, w_hd, track=False)
        stream.synchronize()
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, stream=stream):
            out_g = hybrid(x_hd, ids_hd, w_hd, track=True)
        stream.synchronize()
        g.replay()
        stream.synchronize()
        err_g = rel_l2(out_g, ref_hit)
        assert err_g < 0.01, f"H={H} I={I} midH={mid_h} Graph replay failed: rel_l2={err_g}"
        print(f"  H={H} I={I} midH={mid_h} (interleaved={interleaved}, limit=0.0): prefill_rel_l2={err_p1:.6g}, "
              f"resident_skip_rel_l2={err_p2:.6g}, hybrid_aux_rel_l2={err_hyb:.6g}, graph_rel_l2={err_g:.6g}")
        pool.close()
    print("PASS Test 3!", flush=True)


# ---------------------------------------------------------------------------
# Test 4: Multi-model SGLang Plugin CLI/Env + Qwen4 Qwen2MoeSparseMoeBlock Forward
# ---------------------------------------------------------------------------

def test_multi_model_plugin_and_qwen4_integration():
    print("\n[Test 4] Multi-model SGLang Plugin CLI/Env + Qwen4 SparseMoeBlock Integration...", flush=True)
    from moe_ascend_npu.integrations.qwen4 import (
        extract_mid_hadamard,
        is_qwen4_g32_checkpoint,
        is_qwen4_model_config,
        qwen4_moe_forward,
    )
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    # 4a. Config detection for Qwen4MoeForConditionalGeneration / Qwen4ExpForConditionalGeneration
    qwen4_cfg = SimpleNamespace(
        architectures=["Qwen4MoeForConditionalGeneration"],
        model_type="qwen4_moe",
        text_config=SimpleNamespace(
            model_type="qwen4_moe_text",
            moe_format="quarot_h32_int4_g32_v1",
            quarot_g32_mid_hadamard=128,
            hidden_size=2048,
            moe_intermediate_size=512,
        ),
    )
    qwen4_bf16_cfg = SimpleNamespace(
        architectures=["Qwen4MoeForConditionalGeneration"],
        model_type="qwen4_moe",
        text_config=SimpleNamespace(model_type="qwen4_moe_text", hidden_size=2048),
    )
    assert is_qwen4_model_config(qwen4_cfg)
    assert is_qwen4_g32_checkpoint(qwen4_cfg)
    assert extract_mid_hadamard(qwen4_cfg) == 128
    assert extract_mid_hadamard(qwen4_bf16_cfg) == 32
    assert not is_qwen4_g32_checkpoint(qwen4_bf16_cfg)

    # 4b. UnifiedCacheConfig env & CLI override validation
    old_env = {k: os.environ.get(k) for k in ("MOE_CACHE_SLOTS", "MOE_CACHE_GB", "MOE_CACHE_POLICY", "MOE_PREFILL_WARMSTART")}
    try:
        os.environ["MOE_CACHE_SLOTS"] = "128"
        os.environ["MOE_CACHE_POLICY"] = "cost_aware"
        os.environ["MOE_PREFILL_WARMSTART"] = "1"
        os.environ.pop("MOE_CACHE_GB", None)
        cfg_env = UnifiedCacheConfig.from_env()
        assert cfg_env.active_slots == 128 and cfg_env.policy == "cost_aware" and cfg_env.prefill_warmstart
        os.environ.pop("MOE_CACHE_SLOTS", None)
        os.environ["MOE_CACHE_GB"] = "4.0"
        cfg_gb = UnifiedCacheConfig.from_env()
        resolved_k = cfg_gb.resolve_active_slots(5120, 2304)
        assert resolved_k > 200, resolved_k
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # 4c. End-to-end Qwen2MoeSparseMoeBlock.forward via qwen4_moe_forward on NPU 2
    H, I, E, K = 256, 512, 4, 2
    experts = make_synthetic_g32_experts(E, H, I, seed=909)
    eng = torch.classes.nanovllm.QuaRotG32MoE(E, H, I, 2, [], 2, 10.0)
    for e, parts in enumerate(experts):
        eng.load_expert(e, *parts)
    pool = UnifiedG32ExpertPool(
        H, I, UnifiedCacheConfig(active_slots=2, spare_slots=2, policy="cost_aware", prefill_warmstart=True),
        device="npu:0", topk=K,
    )
    pool.register_layer(0, eng, E)
    pool.initialize(seed_uniform=False, seed_owners=[(0, 0), (0, 1)])
    bridge = CPUBridge(eng)
    hybrid = HybridG32Executor(pool, 0, bridge, limit=10.0)
    streamed = StreamedMoE(
        eng, H, I, E, device="npu:0", tile_rows=16, slots=2, limit=10.0, topk=K,
        cache_pool=pool, layer_id=0, prefill_warmstart=True,
    )

    class _FakeQwen4Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_w = torch.randn(E, H, dtype=torch.bfloat16, device="npu:0") * 0.1
            self.shared_w1 = torch.randn(H, H, dtype=torch.bfloat16, device="npu:0") * 0.02
            self.shared_gate_w = torch.randn(1, H, dtype=torch.bfloat16, device="npu:0") * 0.1
            self.shared_expert = True
            self.reduce_results = False
            method = SimpleNamespace(
                npu_prefill=streamed,
                npu_prefill_min_tokens=12,
                hybrid_executor=hybrid,
                start=lambda x, topk, npu_prefill=False: (
                    streamed.start(x.contiguous(), topk.topk_ids.int().contiguous(), topk.topk_weights.float().contiguous())
                    if npu_prefill
                    else bridge.start(x.contiguous(), topk.topk_ids.int().contiguous(), topk.topk_weights.float().contiguous())
                ),
                finish=lambda t: bridge.finish(t) if isinstance(t, tuple) else streamed.finish(t),
            )
            self.experts = SimpleNamespace(quant_method=method)

        def gate(self, x):
            return x @ self.gate_w.T, None

        def topk(self, x, logits):
            probs = F.softmax(logits.float(), dim=-1)
            w, idx = torch.topk(probs, k=K, dim=-1)
            w = w / w.sum(dim=-1, keepdim=True)
            return StandardTopKOutput(w.float().contiguous(), idx.int().contiguous(), logits)

        def _forward_shared_experts(self, x, apply_gate=True):
            out = x @ self.shared_w1
            if apply_gate:
                g = torch.sigmoid((x @ self.shared_gate_w.T).float()).to(x.dtype)
                out = out * g
            return out

    block = _FakeQwen4Block()
    # Decode mode -> HybridG32Executor + NPU shared_expert
    x_dec = torch.randn(6, H, dtype=torch.bfloat16, device="npu:0")
    fb_dec = SimpleNamespace(forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: False))
    out_dec = qwen4_moe_forward(block, x_dec, forward_batch=fb_dec)
    logits, _ = block.gate(x_dec)
    tk = block.topk(x_dec, logits)
    ref_routed = eng.forward(x_dec.cpu(), tk.topk_ids.cpu(), tk.topk_weights.cpu()).bfloat16()
    ref_shared = block._forward_shared_experts(x_dec, apply_gate=True).cpu()
    err_dec = rel_l2(out_dec, ref_routed + ref_shared)
    assert err_dec < 0.01, err_dec

    # Prefill mode -> StreamedMoE Co-Residency + NPU shared_expert
    x_pre = torch.randn(16, H, dtype=torch.bfloat16, device="npu:0")
    fb_pre = SimpleNamespace(forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: True))
    out_pre = qwen4_moe_forward(block, x_pre, forward_batch=fb_pre)
    logits_p, _ = block.gate(x_pre)
    tk_p = block.topk(x_pre, logits_p)
    ref_pre = eng.forward(x_pre.cpu(), tk_p.topk_ids.cpu(), tk_p.topk_weights.cpu()).bfloat16() + block._forward_shared_experts(x_pre, apply_gate=True).cpu()
    err_pre = rel_l2(out_pre, ref_pre)
    assert err_pre < 0.01, err_pre
    print(f"  Qwen4 SparseMoeBlock forward: decode_hybrid_rel_l2={err_dec:.6g}, prefill_coresidency_rel_l2={err_pre:.6g}")
    pool.close()
    reset_unified_cache_manager()
    print("PASS Test 4!", flush=True)


# ---------------------------------------------------------------------------
# Test 5: Policy Comparison Simulation (cost_aware vs ema_lfu vs static vs prefill_warmstart)
# ---------------------------------------------------------------------------

def simulate_hetero_trace():
    print("\n[Test 5] Policy Comparison (static vs ema_lfu vs cost_aware vs cost_aware+warmstart)...", flush=True)
    rng = np.random.default_rng(20261206)
    L, E, K_topk = 16, 64, 6
    active_slots = 192  # 12 slots/layer avg (18.75% of total experts)

    def sample_topk_batch(probs_l: np.ndarray, v: int, k: int) -> np.ndarray:
        out = np.empty((v, k), dtype=np.int32)
        for row in range(v):
            out[row] = rng.choice(len(probs_l), size=k, replace=False, p=probs_l)
        return out

    # Realistic heterogeneous MoE Top-K (without replacement):
    #   - Layers 0..7: concentrated 7-expert hot core (saturates NPU floor once core is cached)
    #   - Layers 8..15: broad Zipf working set (CPU-bottlenecked under DSpark verify fan-out v=5)
    def make_probs(shift: bool):
        probs = np.zeros((L, E), dtype=np.float64)
        ranks = np.arange(1, E + 1, dtype=np.float64)
        for l in range(L):
            if l < 8:
                p = np.where(ranks <= 7, 1.0 / (ranks ** 0.4), 0.008 / (ranks ** 1.2))
            else:
                p = 1.0 / (ranks ** 0.75)
            p /= p.sum()
            perm = rng.permutation(E)
            if shift:
                perm = np.roll(perm, 12)
            probs[l, perm] = p
        return probs

    probs_dom1 = make_probs(shift=False)
    probs_dom2 = make_probs(shift=True)

    prefill_routes = [sample_topk_batch(probs_dom1[l], 64, K_topk) for l in range(L)]

    steps, shift_step, verify_v = 160, 80, 5
    step_traces = [
        [sample_topk_batch((probs_dom1 if t < shift_step else probs_dom2)[l], verify_v, K_topk) for l in range(L)]
        for t in range(steps)
    ]

    def hetero_layer_ms(active_miss_experts: int, active_hit_experts: int) -> float:
        t_npu = 0.28 + 0.012 * active_hit_experts
        t_cpu = 0.0 if active_miss_experts == 0 else (0.12 + 0.14 * (active_miss_experts ** 0.82))
        return max(t_npu, t_cpu)

    results = {}
    for label, policy, use_warmstart in (
        ("static", "static", False),
        ("ema_lfu", "ema_lfu", False),
        ("cost_aware", "cost_aware", False),
        ("cost_aware+warmstart", "cost_aware", True),
    ):
        cfg = UnifiedCacheConfig(
            active_slots=active_slots,
            spare_slots=16,
            policy=policy,
            prefill_warmstart=use_warmstart,
            update_interval=4,
            warmup_steps=0,
            max_swaps_per_window=16,
            ema_tau_tokens=160.0,
            hysteresis_margin=0.05,
            evict_cooldown_windows=1,
            promote_cooldown_windows=1,
            critical_path_min_weight=0.05,
            prefill_warmstart_fraction=1.0,
        )
        from moe_ascend_npu.offload.expert_cache import uniform_seed_owners

        seed = [] if use_warmstart else uniform_seed_owners(range(L), E, active_slots)
        ctrl = CostAwareEMALFUController(
            cfg, range(L), E, active_slots=active_slots, spare_slots=16, topk=K_topk, seed_owners=seed
        )
        if use_warmstart:
            for l in range(L):
                counts = np.bincount(prefill_routes[l].reshape(-1), minlength=E)
                active_counts = [(e, int(c)) for e, c in enumerate(counts) if c > 0]
                promos = ctrl.plan_prefill_warmstart(l, active_counts, int(counts.sum()))
                retired = ctrl.commit(promos, from_prefill=True)
                if retired:
                    ctrl.recycle(retired)

        total_routes = total_hits = cold_routes = cold_hits = 0
        total_hetero_ms = 0.0
        accum = np.zeros((L, E + 2), dtype=np.int64)
        for t, layer_ids in enumerate(step_traces):
            for l in range(L):
                ids = layer_ids[l].reshape(-1)
                counts = np.bincount(ids, minlength=E)
                res_set = {e for (ll, e) in ctrl.owner_slot if ll == l}
                hits = sum(int(counts[e]) for e in res_set)
                routes = int(ids.size)
                accum[l, :E] += counts
                accum[l, E] += routes
                accum[l, E + 1] += hits
                total_routes += routes
                total_hits += hits
                if t < 20:
                    cold_routes += routes
                    cold_hits += hits
                nz = np.flatnonzero(counts)
                act_hit = sum(1 for e in nz if int(e) in res_set)
                act_miss = int(nz.size) - act_hit
                total_hetero_ms += hetero_layer_ms(act_miss, act_hit)

            if (t + 1) % cfg.update_interval == 0:
                ctrl.observe_window(accum, steps_in_window=cfg.update_interval)
                accum.fill(0)
                plan = ctrl.plan()
                retired = ctrl.commit(plan)
                if retired:
                    ctrl.recycle(retired)

        results[label] = {
            "hit_rate": total_hits / total_routes,
            "cold20_hit_rate": cold_hits / cold_routes,
            "hetero_ms_per_step": total_hetero_ms / steps,
            "swaps": ctrl.replacements,
            "warmstart_promos": ctrl.prefill_promotions,
        }
        r = results[label]
        print(
            f"  {label:22s}: overall_hit={100*r['hit_rate']:5.2f}%, "
            f"cold20_hit={100*r['cold20_hit_rate']:5.2f}%, "
            f"hetero_step_ms={r['hetero_ms_per_step']:5.2f} ms, "
            f"swaps={r['swaps']} (warmstart={r['warmstart_promos']})"
        )

    assert results["ema_lfu"]["hit_rate"] > results["static"]["hit_rate"] + 0.15
    assert results["cost_aware"]["hetero_ms_per_step"] < results["ema_lfu"]["hetero_ms_per_step"]
    assert results["cost_aware+warmstart"]["cold20_hit_rate"] > results["cost_aware"]["cold20_hit_rate"] + 0.15
    assert results["cost_aware+warmstart"]["hetero_ms_per_step"] < results["cost_aware"]["hetero_ms_per_step"]
    print("PASS Test 5!", flush=True)


def test_native_mxfp4_unified_cache_and_coresidency(model_dir: Path):
    """Test 6: Native DeepSeek-V4.1-Flash MXFP4 unified cache, NPUGraph swap & streaming co-residency."""
    print(f"\n[Test 6] Native MXFP4 Unified Cache + Streaming Co-Residency ({model_dir})...", flush=True)
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    sample = next(k for k in index if "experts.0." in k and "layers.0." in k and k.endswith(".weight"))
    prefix = sample.split("experts.0.")[0] + "experts"
    E, H, I, K = 8, 5120, 2304, 6
    dev = torch.device("npu:0")

    def _load(name: str) -> torch.Tensor:
        with safe_open(model_dir / index[name], framework="pt", device="cpu") as sf:
            return sf.get_tensor(name).view(torch.uint8).contiguous()

    def _scale_key(wkey: str) -> str:
        s = wkey[: -len(".weight")] + ".scale"
        return s if s in index else wkey + "_scale_inv"

    engine = torch.classes.nanovllm.MXFP4MoE(E, H, I, 4, [], 16, 10.0, True)
    for e in range(E):
        w1, w3, w2 = f"{prefix}.{e}.w1.weight", f"{prefix}.{e}.w3.weight", f"{prefix}.{e}.w2.weight"
        engine.load_expert(e, _load(w1), _load(_scale_key(w1)), _load(w3), _load(_scale_key(w3)), _load(w2), _load(_scale_key(w2)))

    def _cpu_ref(x_npu, ids_npu, w_npu):
        return engine.forward(x_npu.float().cpu(), ids_npu.cpu(), w_npu.cpu()).to(x_npu.dtype)

    cfg = UnifiedCacheConfig(active_slots=4, spare_slots=2, policy="cost_aware", prefill_warmstart=True, auto_scale_spare=False)
    pool = UnifiedG32ExpertPool(H, I, cfg, device=dev, topk=K, weight_format="mxfp4")
    pool.register_layer(0, engine, E)
    pool.initialize(seed_owners=[(0, 0), (0, 1), (0, 2), (0, 3)])
    bridge = CPUBridge(engine)
    executor = HybridG32Executor(pool, 0, bridge, limit=10.0, backend="native")

    # Zero-recapture NPUGraph replay across live spare-slot swap
    gen = torch.Generator(device=dev).manual_seed(6001)
    cap_stream = torch.npu.Stream(device=dev)
    sx = (torch.randn((2, H), generator=gen, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    sids = torch.tensor([[0, 1, 4, 5, 6, 7], [2, 3, 4, 5, 6, 7]], device=dev, dtype=torch.int32)
    sw = torch.softmax(torch.randn((2, K), generator=gen, device=dev, dtype=torch.float32), dim=-1)
    with torch.npu.stream(cap_stream):
        executor.prepare(2, K, dtype=torch.bfloat16)
        _ = executor(sx, sids, sw, shared_fn=lambda xi, _q: xi * 0.25)
    cap_stream.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=cap_stream):
        sout = executor(sx, sids, sw, shared_fn=lambda xi, _q: xi * 0.25)
    cap_stream.synchronize()

    pool.before_replay()
    graph.replay()
    pool.record_use()
    torch.npu.synchronize()
    err1 = rel_l2(sout, _cpu_ref(sx, sids, sw) + (sx * 0.25).cpu())
    assert err1 < 0.02, f"MXFP4 NPUGraph pre-swap failed: rel_l2={err1}"

    s1, s2 = pool.controller.free_slots.popleft(), pool.controller.free_slots.popleft()
    swaps = [
        SwapPlan(incoming=(0, 4), victim=(0, 0), dst_slot=s1, old_slot=pool.controller.owner_slot[(0, 0)], generation=pool.controller.generation),
        SwapPlan(incoming=(0, 5), victim=(0, 1), dst_slot=s2, old_slot=pool.controller.owner_slot[(0, 1)], generation=pool.controller.generation),
    ]
    assert pool.schedule_swaps(swaps, synchronous=True)
    sx.copy_(torch.randn((2, H), generator=gen, device=dev, dtype=torch.bfloat16) * 0.5)
    sids.copy_(torch.tensor([[4, 5, 2, 3, 0, 1], [5, 4, 6, 7, 0, 2]], device=dev, dtype=torch.int32))
    pool.before_replay()
    graph.replay()
    pool.record_use()
    torch.npu.synchronize()
    err2 = rel_l2(sout, _cpu_ref(sx, sids, sw) + (sx * 0.25).cpu())
    assert err2 < 0.02, f"MXFP4 NPUGraph post-swap failed: rel_l2={err2}"
    pool.close()

    # Streaming Prefill Co-Residency: cold -> HBM->HBM warmstart -> warm resident skip
    cfg_pf = UnifiedCacheConfig(active_slots=4, spare_slots=4, policy="cost_aware", prefill_warmstart=True, auto_scale_spare=False)
    pool2 = UnifiedG32ExpertPool(H, I, cfg_pf, device=dev, topk=K, weight_format="mxfp4")
    pool2.register_layer(0, engine, E)
    pool2.initialize(seed_uniform=False)
    streamed = StreamedMoE(engine, H, I, E, device=dev, tile_rows=128, slots=4, limit=10.0, topk=K, cache_pool=pool2, layer_id=0, prefill_warmstart=True)
    x_pf = (torch.randn((96, H), generator=gen, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    probs = torch.tensor([0.02, 0.02, 0.03, 0.03, 0.25, 0.25, 0.20, 0.20], device=dev)
    ids_pf = torch.multinomial(probs.expand(96, -1), K, replacement=False).to(torch.int32).contiguous()
    w_pf = torch.softmax(torch.randn((96, K), generator=gen, device=dev, dtype=torch.float32), dim=-1)
    ref_pf = _cpu_ref(x_pf, ids_pf, w_pf)

    t1 = streamed.start(x_pf, ids_pf, w_pf)
    out1 = streamed.finish(t1)
    torch.npu.synchronize()
    e_cold = rel_l2(out1, ref_pf)
    assert e_cold < 0.02 and t1.promoted_experts == 4

    t2 = streamed.start(x_pf, ids_pf, w_pf)
    out2 = streamed.finish(t2)
    torch.npu.synchronize()
    e_warm = rel_l2(out2, ref_pf)
    assert e_warm < 0.02 and t2.resident_skips == 4
    pool2.close()
    print(f"  MXFP4 NPUGraph pre={err1:.5f} post={err2:.5f}, Prefill cold={e_cold:.5f} warm={e_warm:.5f} (skips=4, saved={t2.pcie_bytes_saved/(1<<20):.1f} MiB)")
    print("PASS Test 6!", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("/mnt/models/DeepSeek-V4.1-Flash-1017-quarot-int4-g32-v2"),
    )
    parser.add_argument(
        "--mxfp4-model",
        type=Path,
        default=Path("/mnt/models/DeepSeek-V4.1-Flash-1017"),
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import load_library as _load_dsv41
    _load_dsv41()
    physical = torch.ops.dsv41.physical_device(0)
    print(f"Running unified cache runtime verification on logical npu:0 (physical NPU {physical})", flush=True)
    test_fixed_pool_async_replacement_and_graph_replay()
    if args.model.is_dir():
        test_streaming_prefill_coresidency_real_dsv41_weights(args.model)
    else:
        print(f"Skipping real G32 checkpoint test ({args.model} not found)", flush=True)
    test_qwen4_geometries_i512_i640_unclipped_swiglu()
    test_multi_model_plugin_and_qwen4_integration()
    simulate_hetero_trace()
    if args.mxfp4_model.is_dir():
        test_native_mxfp4_unified_cache_and_coresidency(args.mxfp4_model)
    else:
        print(f"Skipping real MXFP4 checkpoint test ({args.mxfp4_model} not found)", flush=True)
    print("\nALL UNIFIED CACHE RUNTIME TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
