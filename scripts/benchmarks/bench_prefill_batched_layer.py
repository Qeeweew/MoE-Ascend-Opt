"""Single-layer 32K-chunk Streaming Prefill microbenchmark and breakdown.

Benchmarks 1 MoE layer at M=32768 (default) across all three thesis model geometries:
  - Qwen4-35B-A3B     (H=2048, I=512,  E=256, K=8,  limit=0.0,  40L, 1.56 MiB/expert)
  - Qwen3.8-Flash-Next(H=2560, I=640,  E=512, K=10, limit=0.0,  48L, 2.43 MiB/expert)
  - DeepSeek-V4.1     (H=5120, I=2304, E=384, K=6,  limit=10.0, 40L, 17.44 MiB/expert)

Measures:
  1. Isolated component breakdown: CPU staging (copy_expert_packed_npu), 1-expert H2D,
     grouped super-slot H2D, and pure NPU execution (resident-only vs full StreamedMoE).
  2. End-to-end single-layer StreamedMoE latency (min/median ms), effective streamed GB/s,
     and projected full-model 32K prefill MoE throughput (tok/s) at multiple resident cache ratios.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from dataclasses import dataclass
from statistics import median

import torch
import torch_npu  # noqa: F401
import nanovllm_ext  # noqa: F401

from moe_ascend_npu.offload.expert_cache import (
    UnifiedCacheConfig,
    UnifiedG32ExpertPool,
    g32_slot_bytes,
)
from moe_ascend_npu.offload.numa import NumaPinnedBuffer, prefill_numa_node
from moe_ascend_npu.offload.prefill import StreamedMoE


@dataclass(frozen=True)
class ModelSpec:
    name: str
    h: int
    i: int
    e: int
    k: int
    limit: float
    layers: int
    resident_fracs: tuple[float, ...]
    probe_group: int


SPECS: dict[str, ModelSpec] = {
    "qwen4": ModelSpec(
        name="Qwen4-35B",
        h=2048,
        i=512,
        e=256,
        k=8,
        limit=0.0,
        layers=40,
        resident_fracs=(0.0, 0.20),
        probe_group=16,
    ),
    "qwen38": ModelSpec(
        name="Qwen3.8-Next",
        h=2560,
        i=640,
        e=512,
        k=10,
        limit=0.0,
        layers=48,
        resident_fracs=(0.0, 0.25, 0.45),
        probe_group=12,
    ),
    "dsv41": ModelSpec(
        name="DeepSeek-V4.1",
        h=5120,
        i=2304,
        e=384,
        k=6,
        limit=10.0,
        layers=40,
        resident_fracs=(0.0, 0.10),
        probe_group=1,
    ),
}


def make_synthetic_expert_templates(h: int, i: int, templates: int = 4, seed: int = 1234):
    """Generate small set of valid G32 raw expert tensors on CPU for fast loading."""
    rng = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(templates):
        w1 = torch.randint(0, 256, (i, h // 2), dtype=torch.uint8, generator=rng)
        s1_nib = torch.randint(0, 256, (i, h // 64), dtype=torch.uint8, generator=rng)
        s1_u = torch.full((i, 1), 0.01, dtype=torch.float32).view(torch.uint8)
        s1 = torch.cat((s1_nib, s1_u), dim=1).contiguous()

        w3 = torch.randint(0, 256, (i, h // 2), dtype=torch.uint8, generator=rng)
        s3_nib = torch.randint(0, 256, (i, h // 64), dtype=torch.uint8, generator=rng)
        s3_u = torch.full((i, 1), 0.01, dtype=torch.float32).view(torch.uint8)
        s3 = torch.cat((s3_nib, s3_u), dim=1).contiguous()

        w2 = torch.randint(0, 256, (h, i // 2), dtype=torch.uint8, generator=rng)
        s2_nib = torch.randint(0, 256, (h, i // 64), dtype=torch.uint8, generator=rng)
        s2_u = torch.full((h, 1), 0.01, dtype=torch.float32).view(torch.uint8)
        s2 = torch.cat((s2_nib, s2_u), dim=1).contiguous()
        out.append((w1, s1, w3, s3, w2, s2))
    return out


def build_engine(spec: ModelSpec, nodes: list[int], workers: int):
    t0 = time.perf_counter()
    engine = torch.classes.nanovllm.QuaRotG32MoE(
        spec.e, spec.h, spec.i, len(nodes), nodes, workers, spec.limit
    )
    templates = make_synthetic_expert_templates(spec.h, spec.i, templates=4)
    for e in range(spec.e):
        engine.load_expert(e, *templates[e % len(templates)])
    load_s = time.perf_counter() - t0
    return engine, load_s


def build_routing(m: int, e: int, k: int, routing: str, seed: int = 777):
    rng = torch.Generator().manual_seed(seed)
    if routing == "uniform":
        ids = (torch.arange(m * k, dtype=torch.int32) % e).reshape(m, k)
    else:
        # Moderate Zipf-like skew where all experts stay active at M=32768
        prob = (torch.arange(1, e + 1, dtype=torch.float32) + 8.0).pow(-0.65)
        prob = prob / prob.sum()
        ids = torch.multinomial(prob.expand(m, -1), k, replacement=False, generator=rng).int()
    weights = torch.rand((m, k), generator=rng, dtype=torch.float32)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    return ids.npu(), weights.npu()


def probe_components(spec: ModelSpec, engine, device: torch.device, slot_bytes: int):
    """Isolated timing probes for CPU staging and 1x vs grouped H2D bandwidth."""
    numa_node = prefill_numa_node(device, None)
    group = max(1, min(spec.probe_group, spec.e))

    # 1. CPU staging (copy_expert_packed_npu) across all E experts
    buf_group = NumaPinnedBuffer(slot_bytes * group, numa_node, device=device)
    try:
        host_single = buf_group.tensor[:slot_bytes]
        # warmup
        for e in range(min(8, spec.e)):
            engine.copy_expert_packed_npu(e, host_single)

        stage_samples = []
        for _ in range(2):
            t0 = time.perf_counter()
            for e in range(spec.e):
                engine.copy_expert_packed_npu(e, host_single)
            stage_samples.append((time.perf_counter() - t0) * 1e3)
        cpu_stage_all_ms = min(stage_samples)

        # 2. H2D 1-expert per call vs grouped super-slot
        dev_group = torch.empty(slot_bytes * group, dtype=torch.uint8, device=device)
        dev_single = dev_group[:slot_bytes]
        h2d_stream = torch.npu.Stream(device=device)
        torch.npu.synchronize(device)

        # warmup
        with torch.npu.stream(h2d_stream):
            dev_single.copy_(host_single, non_blocking=True)
            dev_group.copy_(buf_group.tensor, non_blocking=True)
        h2d_stream.synchronize()

        h2d_1x_samples = []
        for _ in range(3):
            t0 = time.perf_counter()
            with torch.npu.stream(h2d_stream):
                for _e in range(spec.e):
                    dev_single.copy_(host_single, non_blocking=True)
            h2d_stream.synchronize()
            h2d_1x_samples.append((time.perf_counter() - t0) * 1e3)
        h2d_1x_all_ms = min(h2d_1x_samples)

        full_groups, rem = divmod(spec.e, group)
        h2d_grp_samples = []
        for _ in range(3):
            t0 = time.perf_counter()
            with torch.npu.stream(h2d_stream):
                for _g in range(full_groups):
                    dev_group.copy_(buf_group.tensor, non_blocking=True)
                if rem:
                    nbytes = rem * slot_bytes
                    dev_group[:nbytes].copy_(buf_group.tensor[:nbytes], non_blocking=True)
            h2d_stream.synchronize()
            h2d_grp_samples.append((time.perf_counter() - t0) * 1e3)
        h2d_grp_all_ms = min(h2d_grp_samples)
        del dev_group, dev_single
    finally:
        buf_group.close()

    total_bytes = spec.e * slot_bytes
    return {
        "cpu_stage_all_ms": round(cpu_stage_all_ms, 2),
        "cpu_stage_gbps": round((total_bytes / 1e9) / (cpu_stage_all_ms / 1e3), 2),
        "h2d_1x_all_ms": round(h2d_1x_all_ms, 2),
        "h2d_1x_gbps": round((total_bytes / 1e9) / (h2d_1x_all_ms / 1e3), 2),
        "h2d_group_size": group,
        "h2d_group_all_ms": round(h2d_grp_all_ms, 2),
        "h2d_group_gbps": round((total_bytes / 1e9) / (h2d_grp_all_ms / 1e3), 2),
    }


def time_runner(runner: StreamedMoE, x, ids, weights, device, warmup: int, trials: int):
    # Warmup
    for _ in range(warmup):
        out = runner.finish(runner.start(x, ids, weights))
        torch.npu.synchronize(device)
        del out
    samples = []
    for _ in range(trials):
        torch.npu.synchronize(device)
        t0 = time.perf_counter()
        ticket = runner.start(x, ids, weights)
        out = runner.finish(ticket)
        torch.npu.synchronize(device)
        samples.append((time.perf_counter() - t0) * 1e3)
        del out
    return samples, ticket


def run_spec(
    spec: ModelSpec,
    *,
    m: int,
    routing: str,
    nodes: list[int],
    workers: int,
    tile_rows: int,
    slots: int,
    warmup: int,
    trials: int,
    probe_full_resident: bool,
):
    device = torch.device("npu:0")
    slot_bytes = g32_slot_bytes(spec.h, spec.i)
    engine, load_s = build_engine(spec, nodes, workers)
    print(
        f"\n=== {spec.name} (H={spec.h}, I={spec.i}, E={spec.e}, K={spec.k}, "
        f"limit={spec.limit}, {slot_bytes / (1<<20):.2f} MiB/expert, M={m}) "
        f"[loaded in {load_s:.2f}s] ===",
        flush=True,
    )

    probes = probe_components(spec, engine, device, slot_bytes)
    print(
        f"  Probes (all {spec.e}E = {spec.e * slot_bytes / (1<<30):.2f} GiB): "
        f"CPU_stage={probes['cpu_stage_all_ms']:.1f}ms ({probes['cpu_stage_gbps']:.1f} GB/s) | "
        f"H2D_1x={probes['h2d_1x_all_ms']:.1f}ms ({probes['h2d_1x_gbps']:.1f} GB/s) | "
        f"H2D_G{probes['h2d_group_size']}={probes['h2d_group_all_ms']:.1f}ms ({probes['h2d_group_gbps']:.1f} GB/s)",
        flush=True,
    )

    rng = torch.Generator().manual_seed(42)
    x = torch.randn((m, spec.h), generator=rng, dtype=torch.bfloat16).npu()
    ids, weights = build_routing(m, spec.e, spec.k, routing)
    torch.npu.synchronize(device)

    results = []

    # Optional 100%-resident NPU-only compute probe (pure resident execution floor)
    fracs = list(spec.resident_fracs)
    if probe_full_resident and 1.0 not in fracs:
        fracs.append(1.0)

    for res_frac in fracs:
        pool = None
        res_slots = int(round(spec.e * res_frac))
        if res_slots > 0:
            cfg = UnifiedCacheConfig(
                active_slots=res_slots,
                spare_slots=4,
                policy="static",
                prefill_warmstart=False,
            )
            pool = UnifiedG32ExpertPool(
                spec.h,
                spec.i,
                cfg,
                device=device,
                topk=spec.k,
            )
            pool.register_layer(0, engine, spec.e)
            # Seed experts 0..res_slots-1 deterministically (scattered or prefix)
            # Use interleaved stride so resident experts are NOT trivially contiguous
            # (matches realistic EMA-LFU residency distribution!)
            if res_slots < spec.e:
                step = spec.e / res_slots
                seed_experts = sorted({int(i * step) for i in range(res_slots)})
                while len(seed_experts) < res_slots:
                    for cand in range(spec.e):
                        if cand not in seed_experts:
                            seed_experts.append(cand)
                            if len(seed_experts) == res_slots:
                                break
                seed_owners = [(0, e) for e in sorted(seed_experts)]
            else:
                seed_owners = [(0, e) for e in range(spec.e)]
            pool.initialize(seed_uniform=False, seed_owners=seed_owners)
            torch.npu.synchronize(device)

        runner = StreamedMoE(
            engine,
            spec.h,
            spec.i,
            spec.e,
            device=device,
            tile_rows=tile_rows,
            slots=slots,
            limit=spec.limit,
            topk=spec.k,
            cache_pool=pool,
            layer_id=0 if pool is not None else None,
            prefill_warmstart=False,
        )
        samples, ticket = time_runner(runner, x, ids, weights, device, warmup, trials)
        med_ms = median(samples)
        min_ms = min(samples)
        streamed_e = ticket.streamed_experts
        resident_e = ticket.resident_skips
        streamed_bytes = streamed_e * slot_bytes
        eff_gbps = (streamed_bytes / 1e9) / (med_ms / 1e3) if streamed_bytes > 0 else 0.0
        proj_tok_s = m / (spec.layers * med_ms / 1e3)

        # Estimate component contributions for streamed fraction
        stream_frac = streamed_e / spec.e
        est_cpu_ms = probes["cpu_stage_all_ms"] * stream_frac
        est_h2d_1x_ms = probes["h2d_1x_all_ms"] * stream_frac
        est_h2d_grp_ms = probes["h2d_group_all_ms"] * stream_frac
        row = {
            "model": spec.name,
            "h": spec.h,
            "i": spec.i,
            "e": spec.e,
            "k": spec.k,
            "m": m,
            "layers": spec.layers,
            "resident_frac": res_frac,
            "resident_experts": resident_e,
            "streamed_experts": streamed_e,
            "streamed_gib": round(streamed_bytes / (1 << 30), 3),
            "min_ms": round(min_ms, 2),
            "median_ms": round(med_ms, 2),
            "samples_ms": [round(s, 2) for s in samples],
            "eff_streamed_gbps": round(eff_gbps, 2),
            "projected_32k_moe_tok_s": round(proj_tok_s, 1),
            "workspace_mib": round(runner.workspace.workspace_bytes / (1 << 20), 2),
            "est_cpu_stage_ms": round(est_cpu_ms, 2),
            "est_h2d_1x_ms": round(est_h2d_1x_ms, 2),
            "est_h2d_grp_ms": round(est_h2d_grp_ms, 2),
            "probes": probes,
        }
        results.append(row)
        tag = f"res={int(round(res_frac*100)):3d}% ({resident_e:3d}R/{streamed_e:3d}S)"
        print(
            f"  {tag}: median={med_ms:7.2f} ms (min={min_ms:7.2f} ms) | "
            f"eff_BW={eff_gbps:5.2f} GB/s | proj_32K_MoE={proj_tok_s:7.1f} tok/s | "
            f"ws={row['workspace_mib']:.1f} MiB",
            flush=True,
        )

        if pool is not None:
            pool.close()
            del pool
        del runner
        gc.collect()
        torch.npu.empty_cache()

    del x, ids, weights, engine
    gc.collect()
    torch.npu.empty_cache()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=list(SPECS), default=list(SPECS))
    parser.add_argument("--rows", type=int, default=32768)
    parser.add_argument("--routing", choices=("uniform", "skewed"), default="uniform")
    parser.add_argument("--tile-rows", type=int, default=1024)
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--no-full-resident-probe", action="store_true")
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    physical = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    if not physical.isdigit():
        parser.error("Set ASCEND_RT_VISIBLE_DEVICES to one dedicated physical NPU (e.g. 1)")

    torch.set_num_threads(1)
    torch.npu.set_device(0)
    nodes = [0, 1, 2, 3]
    os.environ["NANOVLLM_TP_THREADS_PER_NODE"] = str(args.workers)

    all_results = []
    for key in args.models:
        all_results.extend(
            run_spec(
                SPECS[key],
                m=args.rows,
                routing=args.routing,
                nodes=nodes,
                workers=args.workers,
                tile_rows=args.tile_rows,
                slots=args.slots,
                warmup=args.warmup,
                trials=args.trials,
                probe_full_resident=not args.no_full_resident_probe,
            )
        )

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
    print("\nJSON_SUMMARY_BEGIN")
    print(json.dumps(all_results))
    print("JSON_SUMMARY_END", flush=True)


if __name__ == "__main__":
    main()
