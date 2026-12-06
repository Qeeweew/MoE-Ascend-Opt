#!/usr/bin/env python3
"""Single-layer micro-profiler for HybridG32Executor & UnifiedG32CacheManager on Ascend 910B3.

Measures:
  1. Single-layer Decode/Verify latency (eager & NPUGraph replay) across hit rates
     0%, 25%, 50%, 75%, 100% vs pure CPUBridge baseline, for:
       - Qwen3.8-Flash-Next (H=2560, I=640, E=512, K=10, limit=0.0, M=1,2,3,4)
       - DeepSeek-V4.1      (H=5120, I=2304, E=384, K=6, limit=10.0, M=1,6)
     Supports both L3-warm and DRAM-cold rotating expert IDs so Kunpeng 920 L3 (96 MiB/4-node)
     does not distort CPU miss timing.
  2. Exact per-stage NPU event breakdown + host MXFP4MoEContext overlap timeline
     (submit -> compute_start -> compute_end -> join).
  3. Exact multi-layer (48L Qwen3.8 / 40L DSV4.1) HybridG32Executor HBM footprint
     during multi-shape NPUGraph capture (M=1..4 / M=1,5,6).
  4. UnifiedG32CacheManager before_step / record_use maintenance latency breakdown.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
import nanovllm_ext  # noqa: F401

from moe_ascend_npu.offload.bridge import CPUBridge
from moe_ascend_npu.offload.expert_cache import (
    UnifiedCacheConfig,
    UnifiedG32ExpertPool,
    g32_slot_bytes,
)
from moe_ascend_npu.offload.hybrid_executor import HybridG32Executor
from moe_ascend_npu.offload.quarot_prefill import swiglu_h32_activation


@dataclass(frozen=True)
class ModelSpec:
    name: str
    num_layers: int
    h: int
    i: int
    shared_i: int
    e: int
    k: int
    limit: float
    m_list: tuple[int, ...]
    cold_experts: int  # number of distinct experts loaded to exceed 4-node 96 MiB L3
    graph_shapes: tuple[int, ...]
    typical_cache_slots: int


MODELS: dict[str, ModelSpec] = {
    "qwen38": ModelSpec(
        name="Qwen3.8-Flash-Next",
        num_layers=48,
        h=2560,
        i=640,
        shared_i=640,
        e=512,
        k=10,
        limit=0.0,
        m_list=(1, 2, 3, 4),
        cold_experts=192,  # 192 * 2.43 MiB = 466 MiB >> 96 MiB 4-node L3
        graph_shapes=(1, 2, 3, 4),
        typical_cache_slots=6144,
    ),
    "dsv41": ModelSpec(
        name="DeepSeek-V4.1",
        num_layers=40,
        h=5120,
        i=2304,
        shared_i=2304,
        e=384,
        k=6,
        limit=10.0,
        m_list=(1, 6),
        cold_experts=48,   # 48 * 17.44 MiB = 837 MiB >> 96 MiB 4-node L3
        graph_shapes=(1, 5, 6),
        typical_cache_slots=1024,
    ),
}


def make_synthetic_g32_engine(
    spec: ModelSpec,
    load_count: int,
    *,
    cpu_tp: int = 4,
    threads_per_node: int = 20,
):
    """Build a QuaRotG32MoE handle populated with `load_count` synthetic G32 experts."""
    interleaved = (spec.i % 256 == 0)
    engine = torch.classes.nanovllm.QuaRotG32MoE(
        spec.e,
        spec.h,
        spec.i,
        cpu_tp,
        [],
        threads_per_node,
        float(spec.limit),
        interleaved,
        True,
    )
    rng = np.random.default_rng(2026)

    def _rand_proj(rows: int, depth: int):
        w = torch.from_numpy(rng.integers(0, 256, size=(rows, depth // 2), dtype=np.uint8))
        s = np.empty((rows, depth // 64 + 4), dtype=np.uint8)
        s[:, :-4] = rng.integers(0, 256, size=(rows, depth // 64), dtype=np.uint8)
        units = rng.uniform(0.002, 0.01, size=(rows,)).astype(np.float32)
        s[:, -4:] = units.view(np.uint8).reshape(rows, 4)
        return w.contiguous(), torch.from_numpy(s).contiguous()

    # Create a few template matrices and vary bytes slightly per expert so packing is fast (~0.5-2s)
    t_w1, t_s1 = _rand_proj(spec.i, spec.h)
    t_w3, t_s3 = _rand_proj(spec.i, spec.h)
    t_w2, t_s2 = _rand_proj(spec.h, spec.i)
    for eid in range(min(load_count, spec.e)):
        engine.load_expert(eid, t_w1, t_s1, t_w3, t_s3, t_w2, t_s2)
    return engine


class RealisticSharedMLP:
    """Simulates Qwen3.8 / DSV4.1 NPU-resident shared expert MLP."""

    def __init__(self, spec: ModelSpec, device: torch.device):
        self.spec = spec
        self.w_gate_up = torch.randn(2 * spec.shared_i, spec.h, dtype=torch.bfloat16, device=device) * 0.02
        self.w_down = torch.randn(spec.h, spec.shared_i, dtype=torch.bfloat16, device=device) * 0.02
        self.w_gate = (
            torch.randn(1, spec.h, dtype=torch.bfloat16, device=device) * 0.02
            if spec.name.startswith("Qwen")
            else None
        )

    def __call__(self, x: torch.Tensor, _q=None) -> torch.Tensor:
        gu = F.linear(x, self.w_gate_up)
        g, u = gu.chunk(2, dim=-1)
        if self.spec.limit > 0.0:
            mid = F.silu(g.clamp(max=self.spec.limit)) * u.clamp(-self.spec.limit, self.spec.limit)
        else:
            mid = F.silu(g) * u
        out = F.linear(mid, self.w_down)
        if self.w_gate is not None:
            out = torch.sigmoid(F.linear(x, self.w_gate)) * out
        return out


def build_route_sets(
    m: int,
    k: int,
    hit_pct: int,
    n_loaded: int,
    n_cached: int,
    num_sets: int,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Generate `num_sets` disjoint-ish route ID matrices [M, K] achieving exact hit_pct.

    Cached experts occupy IDs [0, n_cached).
    Missed experts occupy IDs [n_cached, n_loaded).
    Each token selects K distinct experts (realistic Top-K without replacement).
    """
    n_hit_per_tok = int(round(k * hit_pct / 100.0))
    n_miss_per_tok = k - n_hit_per_tok
    n_miss_pool = n_loaded - n_cached
    assert n_cached >= n_hit_per_tok, f"need n_cached>={n_hit_per_tok}, got {n_cached}"
    assert n_miss_pool >= n_miss_per_tok, f"need n_miss_pool>={n_miss_per_tok}, got {n_miss_pool}"

    ids_list = []
    wts_list = []
    miss_cursor = 0
    hit_cursor = 0
    for _ in range(num_sets):
        rows_ids = []
        for _row in range(m):
            row = []
            for _ in range(n_hit_per_tok):
                row.append(hit_cursor % n_cached)
                hit_cursor += 1
            for _ in range(n_miss_per_tok):
                row.append(n_cached + (miss_cursor % n_miss_pool))
                miss_cursor += 1
            rows_ids.append(row)
        ids_list.append(torch.tensor(rows_ids, dtype=torch.int32))
        wts_list.append(torch.full((m, k), 1.0 / k, dtype=torch.float32))
    return ids_list, wts_list


def median_us(values_s: list[float]) -> float:
    return statistics.median(values_s) * 1e6


def profile_stage_breakdown(
    spec: ModelSpec,
    hybrid: HybridG32Executor,
    shared_mlp: RealisticSharedMLP,
    x: torch.Tensor,
    ids_sets: list[torch.Tensor],
    wts_sets: list[torch.Tensor],
    iters: int,
    device: torch.device,
) -> dict[str, float]:
    """Measure per-stage NPU event durations and host CPU callback timeline (eager)."""
    m, k = ids_sets[0].shape
    ctx = hybrid.prepare(m, k, x.dtype)
    slot_table = hybrid.pool.layer_slot_table(hybrid.layer_id)
    histogram = hybrid.pool.layer_histogram(hybrid.layer_id)
    stream = torch.npu.current_stream(device)

    stages = [
        "route_split",
        "bridge_start",
        "h32_quant",
        "gather_qint8",
        "gemm_w13",
        "swiglu_h32",
        "gemm_w2",
        "weighted_combine",
        "shared_mlp",
        "bridge_finish",
        "final_add",
    ]
    stage_ms: dict[str, list[float]] = {s: [] for s in stages}
    cpu_wakeup_us: list[float] = []
    cpu_compute_us: list[float] = []
    cpu_slack_us: list[float] = []  # join_ns - compute_end_ns (>0: CPU done early, <0: NPU stalled)
    total_ms: list[float] = []

    # Warmup
    for idx in range(5):
        ids = ids_sets[idx % len(ids_sets)].to(device)
        wts = wts_sets[idx % len(wts_sets)].to(device)
        _ = hybrid(x, ids, wts, shared_fn=shared_mlp, track=True)
    torch.npu.synchronize(device)

    evs = [torch.npu.Event(enable_timing=True) for _ in range(len(stages) + 1)]
    for idx in range(iters):
        ids = ids_sets[idx % len(ids_sets)].to(device)
        wts = wts_sets[idx % len(wts_sets)].to(device)
        torch.npu.synchronize(device)

        evs[0].record(stream)
        hybrid.kernel_ops.route_split(
            ids,
            slot_table,
            None,
            ctx.hit_meta,
            ctx.hit_order,
            ctx.hit_route_idx,
            ctx.miss_ids,
            histogram,
            capacity=hybrid.pool.capacity,
            track=True,
            scratch_ctx=ctx,
        )
        evs[1].record(stream)

        use_direct = getattr(hybrid, "_has_direct_bridge", False) and hasattr(ctx, "cpu_out")
        if use_direct:
            cpu_ctx = hybrid.bridge.context(x, ctx.miss_ids)
            torch.ops.nanovllm.mxfp4_moe_npu_start(x, ctx.miss_ids, wts, cpu_ctx)
            ticket = (cpu_ctx,)
        else:
            ticket = hybrid.bridge.start(x, ctx.miss_ids, wts)
        evs[2].record(stream)

        hybrid.dsv41.h32_quant(x, ctx.qx, ctx.scales, False, None)
        evs[3].record(stream)

        hybrid.kernel_ops.gather_qint8(
            ctx.qx,
            ctx.scales,
            ctx.hit_order,
            ctx.hit_meta,
            ctx.sorted_qx,
            ctx.sorted_scales,
            inverse=ctx.inverse,
            topk=k,
        )
        evs[4].record(stream)

        hybrid.dsv41.int4_g32_a8(
            ctx.sorted_qx,
            *hybrid.pool.gate_up_weights,
            ctx.sorted_scales,
            ctx.hit_meta,
            ctx.gate_up,
            ctx.scratch,
            False,
        )
        evs[5].record(stream)

        count_view = ctx.hit_meta[1:2]
        swiglu_h32_activation(
            ctx.gate_up,
            hybrid.limit,
            hybrid.interleaved,
            out_codes=ctx.qmid,
            out_scales=ctx.smid,
            mid_pad=ctx.mid_pad,
            qmid_pad=ctx.qmid_pad,
            count=count_view,
            dsv41_lib=hybrid.dsv41,
        )
        evs[6].record(stream)

        hybrid.dsv41.int4_g32_a8(
            ctx.qmid,
            *hybrid.pool.down_weights,
            ctx.smid,
            ctx.hit_meta,
            ctx.values,
            ctx.scratch,
            False,
        )
        evs[7].record(stream)

        hybrid.kernel_ops.weighted_combine(
            ctx.values,
            wts,
            ctx.hit_order,
            ctx.hit_route_idx,
            ctx.hit_meta,
            ctx.hit_out,
            out_hit_ids=ctx.out_hit_ids,
            inverse=ctx.inverse,
        )
        evs[8].record(stream)

        shared_out = shared_mlp(x, (ctx.qx, ctx.scales))
        evs[9].record(stream)

        if use_direct:
            torch.ops.nanovllm.mxfp4_moe_npu_wait_out(ctx.cpu_out, ticket[0])
            hybrid.bridge.record_use(ticket[0], device)
            cpu_out = ctx.cpu_out
        else:
            cpu_out = hybrid.bridge.finish(ticket)
        evs[10].record(stream)

        _out = ctx.hit_out.to(x.dtype) + cpu_out + shared_out
        evs[11].record(stream)

        torch.npu.synchronize(device)
        for si, sname in enumerate(stages):
            stage_ms[sname].append(float(evs[si].elapsed_time(evs[si + 1])))
        total_ms.append(float(evs[0].elapsed_time(evs[-1])))

        # Extract host CPU callback timestamps from MXFP4MoEContext
        cpu_ctx = ticket[0]
        submit_ns, comp_start_ns, comp_end_ns, join_ns = cpu_ctx.timing()
        if submit_ns > 0 and comp_end_ns > 0 and join_ns > 0:
            cpu_wakeup_us.append((comp_start_ns - submit_ns) / 1e3)
            cpu_compute_us.append((comp_end_ns - comp_start_ns) / 1e3)
            cpu_slack_us.append((join_ns - comp_end_ns) / 1e3)

    res = {s: round(statistics.median(stage_ms[s]) * 1e3, 1) for s in stages}
    res["total_events_us"] = round(statistics.median(total_ms) * 1e3, 1)
    if cpu_compute_us:
        res["host_cpu_wakeup_us"] = round(statistics.median(cpu_wakeup_us), 1)
        res["host_cpu_compute_us"] = round(statistics.median(cpu_compute_us), 1)
        res["host_cpu_slack_us"] = round(statistics.median(cpu_slack_us), 1)
    return res


def profile_model_latency(
    spec: ModelSpec,
    *,
    device: torch.device,
    iters: int = 30,
    cold_dram: bool = True,
    with_shared: bool = True,
) -> dict:
    print(f"\n{'=' * 92}")
    print(
        f"MODEL: {spec.name} | H={spec.h}, I={spec.i}, E={spec.e}, K={spec.k}, "
        f"limit={spec.limit}, interleaved={spec.i % 256 == 0} | cold_dram={cold_dram}"
    )
    print(f"{'=' * 92}")

    # Load enough experts for cold DRAM misses + cached hits
    n_cached = max(spec.k * max(spec.m_list), 48)
    n_miss_needed = spec.cold_experts if cold_dram else max(spec.k * max(spec.m_list), 48)
    n_loaded = min(spec.e, n_cached + n_miss_needed)
    n_cached = min(n_cached, n_loaded - spec.k)

    t_load0 = time.perf_counter()
    engine = make_synthetic_g32_engine(spec, n_loaded)
    t_load = time.perf_counter() - t_load0
    print(
        f"Loaded {n_loaded}/{spec.e} experts on CPU ({engine.packed_bytes() / (1 << 20):.1f} MiB packed) "
        f"in {t_load:.2f}s | cached_pool={n_cached} experts"
    )

    pool = UnifiedG32ExpertPool(
        spec.h,
        spec.i,
        UnifiedCacheConfig(active_slots=n_cached, spare_slots=4, policy="static"),
        device=device,
        topk=spec.k,
    )
    pool.register_layer(0, engine, spec.e)
    pool.initialize(seed_uniform=False, seed_owners=[(0, eid) for eid in range(n_cached)])

    bridge = CPUBridge(engine)
    hybrid = HybridG32Executor(pool, 0, bridge, limit=spec.limit)
    shared_mlp = RealisticSharedMLP(spec, device) if with_shared else None

    print(
        f"HybridG32Executor backend: use_native={hybrid.kernel_ops.use_native}, "
        f"scratch_bytes={hybrid.scratch_bytes / (1 << 20):.2f} MiB, "
        f"use_aux_stream={hybrid.use_aux_stream}"
    )

    hit_rates = (0, 25, 50, 75, 100)
    results = {"model": spec.name, "use_native": hybrid.kernel_ops.use_native, "by_m": {}}

    for m in spec.m_list:
        print(f"\n--- {spec.name} | M={m} (K={spec.k}, total_routes={m * spec.k}) ---")
        x = torch.randn(m, spec.h, dtype=torch.bfloat16, device=device)
        num_sets = 24 if cold_dram else 1

        # 1. Pure CPU CPUBridge baseline (no HybridG32Executor)
        base_ids_cpu, base_wts_cpu = build_route_sets(m, spec.k, 0, n_loaded, n_cached, num_sets)
        base_ids_dev = [t.to(device) for t in base_ids_cpu]
        base_wts_dev = [t.to(device) for t in base_wts_cpu]

        # Eager pure CPU baseline
        for i_w in range(5):
            tk = bridge.start(x, base_ids_dev[i_w % num_sets], base_wts_dev[i_w % num_sets])
            sh = shared_mlp(x) if shared_mlp is not None else None
            out_b = bridge.finish(tk)
            if sh is not None:
                _ = out_b + sh
        torch.npu.synchronize(device)

        eager_base_times = []
        for i_it in range(iters):
            torch.npu.synchronize(device)
            t0 = time.perf_counter()
            tk = bridge.start(x, base_ids_dev[i_it % num_sets], base_wts_dev[i_it % num_sets])
            sh = shared_mlp(x) if shared_mlp is not None else None
            out_b = bridge.finish(tk)
            if sh is not None:
                _ = out_b + sh
            torch.npu.synchronize(device)
            eager_base_times.append(time.perf_counter() - t0)
        eager_base_us = median_us(eager_base_times)

        # NPUGraph pure CPU baseline
        g_stream = torch.npu.Stream(device=device)
        g_ids = base_ids_dev[0].clone()
        g_wts = base_wts_dev[0].clone()
        with torch.npu.stream(g_stream):
            tk = bridge.start(x, g_ids, g_wts)
            sh = shared_mlp(x) if shared_mlp is not None else None
            out_b = bridge.finish(tk)
            if sh is not None:
                _ = out_b + sh
        g_stream.synchronize()

        g_base = torch.npu.NPUGraph()
        with torch.npu.graph(g_base, stream=g_stream):
            tk = bridge.start(x, g_ids, g_wts)
            sh = shared_mlp(x) if shared_mlp is not None else None
            out_b = bridge.finish(tk)
            if sh is not None:
                _g_base_out = out_b + sh
        g_stream.synchronize()

        for i_w in range(5):
            g_ids.copy_(base_ids_dev[i_w % num_sets])
            with torch.npu.stream(g_stream):
                g_base.replay()
            g_stream.synchronize()

        graph_base_times = []
        for i_it in range(iters):
            g_ids.copy_(base_ids_dev[i_it % num_sets])
            torch.npu.synchronize(device)
            t0 = time.perf_counter()
            with torch.npu.stream(g_stream):
                g_base.replay()
            g_stream.synchronize()
            graph_base_times.append(time.perf_counter() - t0)
        graph_base_us = median_us(graph_base_times)

        # Capture ONE HybridG32Executor NPUGraph for this M (reuse across all hit rates!)
        with torch.npu.stream(g_stream):
            hybrid.prepare(m, spec.k, torch.bfloat16)
            _ = hybrid(x, g_ids, g_wts, shared_fn=shared_mlp, track=True)
        g_stream.synchronize()

        g_hyb = torch.npu.NPUGraph()
        with torch.npu.graph(g_hyb, stream=g_stream):
            _g_hyb_out = hybrid(x, g_ids, g_wts, shared_fn=shared_mlp, track=True)
        g_stream.synchronize()

        m_entry = {
            "pure_cpu_eager_us": round(eager_base_us, 1),
            "pure_cpu_graph_us": round(graph_base_us, 1),
            "hit_rates": {},
            "breakdowns": {},
        }
        print(
            f"  {'Case':22s} | {'Eager (us)':>10s} | {'Graph (us)':>10s} | "
            f"{'Graph Spd':>9s} | {'CPU comp':>9s} | {'Wakeup':>7s} | {'Slack':>8s}"
        )
        print(
            f"  {'pure_cpu_bridge (0%)':22s} | {eager_base_us:10.1f} | {graph_base_us:10.1f} | "
            f"{1.00:8.2f}x | {'-':>9s} | {'-':>7s} | {'-':>8s}"
        )

        for hp in hit_rates:
            ids_cpu, wts_cpu = build_route_sets(m, spec.k, hp, n_loaded, n_cached, num_sets)
            ids_dev = [t.to(device) for t in ids_cpu]
            wts_dev = [t.to(device) for t in wts_cpu]

            # Eager timing
            for i_w in range(5):
                _ = hybrid(x, ids_dev[i_w % num_sets], wts_dev[i_w % num_sets], shared_fn=shared_mlp, track=True)
            torch.npu.synchronize(device)
            e_times = []
            for i_it in range(iters):
                torch.npu.synchronize(device)
                t0 = time.perf_counter()
                _ = hybrid(x, ids_dev[i_it % num_sets], wts_dev[i_it % num_sets], shared_fn=shared_mlp, track=True)
                torch.npu.synchronize(device)
                e_times.append(time.perf_counter() - t0)
            e_us = median_us(e_times)

            # Graph replay timing (with input ids rotation outside timer)
            for i_w in range(5):
                g_ids.copy_(ids_dev[i_w % num_sets])
                g_wts.copy_(wts_dev[i_w % num_sets])
                with torch.npu.stream(g_stream):
                    g_hyb.replay()
                g_stream.synchronize()

            g_times = []
            for i_it in range(iters):
                g_ids.copy_(ids_dev[i_it % num_sets])
                g_wts.copy_(wts_dev[i_it % num_sets])
                torch.npu.synchronize(device)
                t0 = time.perf_counter()
                with torch.npu.stream(g_stream):
                    g_hyb.replay()
                g_stream.synchronize()
                g_times.append(time.perf_counter() - t0)
            g_us = median_us(g_times)

            # Detailed stage breakdown for 0%, 50%, 75%, 100%
            bd = None
            if hp in (0, 25, 50, 75, 100):
                bd = profile_stage_breakdown(
                    spec, hybrid, shared_mlp or (lambda inp, _q: inp.new_zeros(inp.shape)),
                    x, ids_cpu, wts_cpu, min(iters, 20), device,
                )
                m_entry["breakdowns"][str(hp)] = bd

            spd = graph_base_us / max(g_us, 1e-6)
            c_comp = f"{bd.get('host_cpu_compute_us', 0.0):.1f}" if bd else "-"
            c_wake = f"{bd.get('host_cpu_wakeup_us', 0.0):.1f}" if bd else "-"
            c_slk = f"{bd.get('host_cpu_slack_us', 0.0):+.1f}" if bd else "-"
            print(
                f"  {f'hybrid hit={hp:3d}%':22s} | {e_us:10.1f} | {g_us:10.1f} | "
                f"{spd:8.2f}x | {c_comp:>9s} | {c_wake:>7s} | {c_slk:>8s}"
            )
            m_entry["hit_rates"][str(hp)] = {
                "eager_us": round(e_us, 1),
                "graph_us": round(g_us, 1),
                "graph_speedup_vs_cpu": round(spd, 3),
            }

        # Print stage breakdown table for M=1 and max M
        if m in (spec.m_list[0], spec.m_list[-1]):
            print(f"\n  [Stage Breakdown (us) for {spec.name} M={m}]")
            keys = [
                "route_split", "bridge_start", "h32_quant", "gather_qint8",
                "gemm_w13", "swiglu_h32", "gemm_w2", "weighted_combine",
                "shared_mlp", "bridge_finish", "final_add", "total_events_us",
                "host_cpu_wakeup_us", "host_cpu_compute_us", "host_cpu_slack_us",
            ]
            hdr = f"  {'Stage':22s}" + "".join(f" | {f'hit={hp}%':>9s}" for hp in (0, 25, 50, 75, 100))
            print(hdr)
            for kname in keys:
                row_s = f"  {kname:22s}"
                for hp in (0, 25, 50, 75, 100):
                    val = m_entry["breakdowns"].get(str(hp), {}).get(kname, 0.0)
                    row_s += f" | {val:9.1f}"
                print(row_s)

        results["by_m"][str(m)] = m_entry
        del g_base, g_hyb
        gc.collect()
        torch.npu.empty_cache()

    pool.close()
    del pool, hybrid, bridge, engine, shared_mlp
    gc.collect()
    torch.npu.empty_cache()
    return results


def profile_hbm_footprint(spec: ModelSpec, device: torch.device) -> dict:
    """Measure EXACT HBM footprint of L layers of HybridG32Executor across multi-shape Graph capture."""
    print(f"\n{'=' * 92}")
    print(
        f"HBM FOOTPRINT AUDIT: {spec.name} ({spec.num_layers}L x {spec.e}E, K={spec.k}, "
        f"graph_shapes={spec.graph_shapes}, typical_slots={spec.typical_cache_slots})"
    )
    print(f"{'=' * 92}")

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.synchronize(device)
    base_alloc = torch.npu.memory_allocated(device)

    # Create 1 tiny engine shared across L layers so CPU RAM stays small while NPU HBM is 100% real
    engine = make_synthetic_g32_engine(spec, load_count=max(spec.k * 2, 16), cpu_tp=1, threads_per_node=4)
    # Use a small pool (16 active slots) to measure executor overhead cleanly, and compute exact full-pool size
    pool = UnifiedG32ExpertPool(
        spec.h,
        spec.i,
        UnifiedCacheConfig(active_slots=16, spare_slots=4, policy="static"),
        device=device,
        topk=spec.k,
    )
    for lid in range(spec.num_layers):
        pool.register_layer(lid, engine, spec.e)
    pool.initialize(seed_uniform=False, seed_owners=[(0, eid) for eid in range(16)])

    torch.npu.synchronize(device)
    after_pool = torch.npu.memory_allocated(device)

    executors = [
        HybridG32Executor(pool, lid, CPUBridge(engine), limit=spec.limit)
        for lid in range(spec.num_layers)
    ]
    torch.npu.synchronize(device)
    after_init = torch.npu.memory_allocated(device)

    stream = torch.npu.Stream(device=device)
    graphs = []
    per_shape_delta = {}
    prev = after_init

    for m in spec.graph_shapes:
        x = torch.randn(m, spec.h, dtype=torch.bfloat16, device=device)
        ids = torch.zeros((m, spec.k), dtype=torch.int32, device=device)
        wts = torch.full((m, spec.k), 1.0 / spec.k, dtype=torch.float32, device=device)
        with torch.npu.stream(stream):
            for ex in executors:
                ex.prepare(m, spec.k, torch.bfloat16)
            for ex in executors:
                _ = ex(x, ids, wts, track=False)
        stream.synchronize()

        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, stream=stream):
            cur = x
            for ex in executors:
                cur = ex(cur, ids, wts, track=False)
        stream.synchronize()
        graphs.append((g, x, ids, wts, cur))

        now = torch.npu.memory_allocated(device)
        per_shape_delta[f"M={m}"] = round((now - prev) / (1 << 20), 2)
        prev = now

    total_exec_mib = (prev - after_pool) / (1 << 20)

    # Deduplicated tensor-level accounting across all executors' contexts
    seen_ptrs: set[tuple[int, int]] = set()
    cat_bytes = {"scratch": 0, "hit_meta": 0, "fallback_only": 0, "activations": 0, "pad_bufs": 0}
    fallback_fields = {
        "meta_local", "out_hit_ids", "counts", "offsets", "bucket_ws",
        "inverse", "zero_i32", "neg1_i32", "entry_idx", "row_idx",
    }
    act_fields = {
        "hit_order", "hit_route_idx", "miss_ids", "qx", "scales",
        "sorted_qx", "sorted_scales", "gate_up", "qmid", "smid", "values", "hit_out",
        "cpu_out", "cpu_out_fp32",
    }
    pad_fields = {"mid_pad", "qmid_pad"}

    def _account(ctx):
        for fname in ctx.__dataclass_fields__:
            val = getattr(ctx, fname)
            if isinstance(val, torch.Tensor):
                storage = val.untyped_storage()
                key = (int(storage.data_ptr()), int(storage.nbytes()))
                if key in seen_ptrs:
                    continue
                seen_ptrs.add(key)
                nb = int(val.nbytes)
                if fname == "scratch":
                    cat_bytes["scratch"] += nb
                elif fname == "hit_meta":
                    cat_bytes["hit_meta"] += nb
                elif fname in fallback_fields:
                    cat_bytes["fallback_only"] += nb
                elif fname in act_fields:
                    cat_bytes["activations"] += nb
                elif fname in pad_fields:
                    cat_bytes["pad_bufs"] += nb

    for ex in executors:
        for ctx in ex._graph_contexts.values():
            _account(ctx)
        for ctx in ex._eager_contexts.values():
            _account(ctx)

    print(f"  Pool weights+meta (test 16 slots): {(after_pool - base_alloc) / (1 << 20):.2f} MiB")
    print(f"  {spec.num_layers}L HybridG32Executor.__init__: {(after_init - after_pool) / (1 << 20):.2f} MiB")
    for k_m, mb in per_shape_delta.items():
        print(f"  Capture {k_m:4s} ({spec.num_layers}L) delta:      {mb:8.2f} MiB")
    print(f"  TOTAL Executor+Capture HBM:        {total_exec_mib:8.2f} MiB ({total_exec_mib / 1024:.3f} GiB)")
    print("  Deduplicated _HybridContext tensor breakdown:")
    for cname, b in cat_bytes.items():
        print(f"    {cname:16s}: {b / (1 << 20):8.2f} MiB")

    # Project full typical capacity hit_meta impact if hit_meta scales with capacity
    extra_hit_meta_if_cap = 0.0
    if executors and executors[0]._graph_contexts:
        sample_ctx = next(iter(executors[0]._graph_contexts.values()))
        actual_meta_elems = sample_ctx.hit_meta.numel()
        if actual_meta_elems > 4 * (spec.e + 1) and actual_meta_elems >= 4 * (pool.capacity + 1):
            # Scales with capacity rather than min(E, capacity)
            n_unique_meta = len({
                id(c.hit_meta.untyped_storage())
                for ex in executors
                for c in list(ex._graph_contexts.values()) + list(ex._eager_contexts.values())
            })
            extra_hit_meta_if_cap = (
                n_unique_meta * 4 * (spec.typical_cache_slots - pool.capacity) * 4 / (1 << 20)
            )
            print(
                f"  Additional hit_meta HBM at typical_slots={spec.typical_cache_slots}: "
                f"+{extra_hit_meta_if_cap:.2f} MiB"
            )

    res = {
        "model": spec.name,
        "layers": spec.num_layers,
        "graph_shapes": list(spec.graph_shapes),
        "per_shape_delta_mib": per_shape_delta,
        "total_exec_capture_mib": round(total_exec_mib, 2),
        "total_exec_capture_gib": round(total_exec_mib / 1024.0, 3),
        "context_breakdown_mib": {k: round(v / (1 << 20), 2) for k, v in cat_bytes.items()},
        "extra_hit_meta_at_typical_slots_mib": round(extra_hit_meta_if_cap, 2),
    }

    del graphs, executors
    pool.close()
    del pool, engine
    gc.collect()
    torch.npu.empty_cache()
    return res


def profile_cache_maintenance(spec: ModelSpec, device: torch.device) -> dict:
    """Measure UnifiedG32ExpertPool.before_step() and record_use() overhead per decode step."""
    print(f"\n{'=' * 92}")
    print(f"CACHE MAINTENANCE OVERHEAD: {spec.name} ({spec.num_layers}L x {spec.e}E)")
    print(f"{'=' * 92}")
    engine = make_synthetic_g32_engine(spec, load_count=64, cpu_tp=4, threads_per_node=20)
    cfg = UnifiedCacheConfig(
        active_slots=48,
        spare_slots=8,
        policy="cost_aware",
        update_interval=16,
        warmup_steps=0,
        max_swaps_per_window=8,
    )
    pool = UnifiedG32ExpertPool(spec.h, spec.i, cfg, device=device, topk=spec.k)
    for lid in range(spec.num_layers):
        pool.register_layer(lid, engine, spec.e)
    pool.initialize(seed_uniform=False, seed_owners=[(lid % spec.num_layers, lid % 32) for lid in range(48)])

    # Simulate realistic route histogram updates between steps
    step_us = []
    record_us = []
    for step in range(80):
        # Touch a few hot experts in histogram on device
        pool.route_histogram[:, 32 : 32 + spec.k] += 1
        pool.route_histogram[:, -2] += 1
        t0 = time.perf_counter()
        pool.before_step()
        t1 = time.perf_counter()
        pool.record_use()
        t2 = time.perf_counter()
        step_us.append((t1 - t0) * 1e6)
        record_us.append((t2 - t1) * 1e6)
        # Small sleep (~2ms) to let async thread finish export cleanly
        if step % 16 == 1:
            time.sleep(0.01)

    pool.flush_pending()
    torch.npu.synchronize(device)
    m = pool.metrics()
    step_sorted = sorted(step_us)
    rec_sorted = sorted(record_us)
    out = {
        "before_step_median_us": round(step_sorted[len(step_sorted) // 2], 1),
        "before_step_p95_us": round(step_sorted[int(0.95 * len(step_sorted))], 1),
        "before_step_max_us": round(step_sorted[-1], 1),
        "record_use_median_us": round(rec_sorted[len(rec_sorted) // 2], 1),
        "replacements": m["telemetry"]["replacements"],
        "export_ms": m["timing"]["export_ms"],
        "h2d_ms": m["timing"]["h2d_ms"],
        "publish_us": m["timing"]["publish_us"],
    }
    print(
        f"  before_step(): median={out['before_step_median_us']} us, "
        f"p95={out['before_step_p95_us']} us, max={out['before_step_max_us']} us"
    )
    print(f"  record_use():  median={out['record_use_median_us']} us")
    print(
        f"  async swaps={out['replacements']} | export_ms={out['export_ms']} | "
        f"h2d_ms={out['h2d_ms']} | publish_us={out['publish_us']}"
    )
    pool.close()
    del pool, engine
    gc.collect()
    torch.npu.empty_cache()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS.keys()),
        default=["qwen38", "dsv41"],
    )
    parser.add_argument("--iters", type=int, default=25)
    parser.add_argument("--hot-l3", action="store_true", help="Do not rotate expert IDs (L3-hot CPU)")
    parser.add_argument("--no-shared", action="store_true", help="Disable realistic shared MLP")
    parser.add_argument("--skip-hbm", action="store_true")
    parser.add_argument("--skip-maint", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    torch.npu.set_device(0)
    device = torch.device("npu:0")

    report = {"latency": {}, "hbm": {}, "maintenance": {}}
    for mkey in args.models:
        spec = MODELS[mkey]
        report["latency"][mkey] = profile_model_latency(
            spec,
            device=device,
            iters=args.iters,
            cold_dram=not args.hot_l3,
            with_shared=not args.no_shared,
        )
        if not args.skip_hbm:
            report["hbm"][mkey] = profile_hbm_footprint(spec, device)
        if not args.skip_maint:
            report["maintenance"][mkey] = profile_cache_maintenance(spec, device)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2))
        print(f"\nSaved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
