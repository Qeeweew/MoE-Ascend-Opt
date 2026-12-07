"""Benchmark Unified G32 Expert Cache policies and live NPU 2 Graph replay latency.

Compares ``static``, ``ema_lfu``, ``cost_aware``, and ``cost_aware + prefill_warmstart``
across realistic without-replacement Top-K DeepSeek-V4.1 (40L x 384E, top6, DSpark v=5)
and Qwen4-35B-A3B (40L x 256E, top8, MTP v=4) domain-shift + skewed-layer workloads,
and measures real Ascend 910B3 NPUGraph hybrid replay latency vs 100% CPU offload.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

from moe_ascend_npu.offload.expert_cache import (
    CostAwareEMALFUController,
    UnifiedCacheConfig,
    uniform_seed_owners,
)


def _sample_topk(probs_l: np.ndarray, v: int, k: int, rng: np.random.Generator) -> np.ndarray:
    out = np.empty((v, k), dtype=np.int32)
    n = len(probs_l)
    for row in range(v):
        out[row] = rng.choice(n, size=k, replace=False, p=probs_l)
    return out


def run_trace_benchmark(
    *,
    name: str,
    num_layers: int,
    num_experts: int,
    topk: int,
    active_slots: int,
    verify_tokens: int,
    steps: int,
    shift_step: int,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)

    def make_probs(shift: bool) -> np.ndarray:
        probs = np.zeros((num_layers, num_experts), dtype=np.float64)
        ranks = np.arange(1, num_experts + 1, dtype=np.float64)
        half = num_layers // 2
        core = max(topk + 2, 10)
        for l in range(num_layers):
            if l < half:
                p = np.where(ranks <= core, 1.0 / (ranks ** 0.45), 0.005 / (ranks ** 1.25))
            else:
                p = 1.0 / (ranks ** 0.80)
            p /= p.sum()
            perm = rng.permutation(num_experts)
            if shift:
                perm = np.roll(perm, max(12, num_experts // 10))
            probs[l, perm] = p
        return probs

    p1 = make_probs(False)
    p2 = make_probs(True)

    prefill_ids = [_sample_topk(p1[l], 128, topk, rng) for l in range(num_layers)]
    traces = [
        [_sample_topk((p1 if t < shift_step else p2)[l], verify_tokens, topk, rng) for l in range(num_layers)]
        for t in range(steps)
    ]

    def layer_hetero_ms(miss_experts: int, hit_experts: int) -> float:
        t_npu = 0.28 + 0.012 * hit_experts
        t_cpu = 0.0 if miss_experts == 0 else (0.12 + 0.14 * (miss_experts ** 0.82))
        return max(t_npu, t_cpu)

    out = {
        "workload": name,
        "layers": num_layers,
        "experts": num_experts,
        "topk": topk,
        "active_slots": active_slots,
        "verify_tokens": verify_tokens,
        "policies": {},
    }

    # Baseline: Global LRU bounded by identical window & swap-budget constraints
    lru_spare = min(32, max(16, active_slots // 32))
    lru_map: "OrderedDict[tuple[int, int], int]" = OrderedDict(
        ((int(l), int(e)), idx)
        for idx, (l, e) in enumerate(uniform_seed_owners(range(num_layers), num_experts, active_slots))
    )
    lru_total_r = lru_total_h = lru_cold_r = lru_cold_h = lru_post_r = lru_post_h = 0
    lru_hetero_ms = 0.0
    lru_swaps = 0
    lru_t_ctrl = 0.0
    lru_window_misses: list[tuple[int, int]] = []
    for t, layer_ids in enumerate(traces):
        for l in range(num_layers):
            ids = layer_ids[l].reshape(-1)
            cnt = np.bincount(ids, minlength=num_experts)
            nz = np.flatnonzero(cnt)
            ah = 0
            for e_np in nz:
                key = (l, int(e_np))
                if key in lru_map:
                    lru_map.move_to_end(key)
                    ah += 1
                    c_e = int(cnt[e_np])
                    lru_total_h += c_e
                    if t < 20:
                        lru_cold_h += c_e
                    if t >= shift_step:
                        lru_post_h += c_e
                else:
                    lru_window_misses.append(key)
            r = int(ids.size)
            lru_total_r += r
            if t < 20:
                lru_cold_r += r
            if t >= shift_step:
                lru_post_r += r
            am = int(nz.size) - ah
            lru_hetero_ms += layer_hetero_ms(am, ah)
        if (t + 1) % 4 == 0:
            t0 = time.perf_counter()
            # Admit most recently missed unique experts up to spare swap budget
            seen_m: set[tuple[int, int]] = set()
            admits: list[tuple[int, int]] = []
            for key in reversed(lru_window_misses):
                if key not in lru_map and key not in seen_m:
                    seen_m.add(key)
                    admits.append(key)
                    if len(admits) >= lru_spare:
                        break
            for key in admits:
                _, slot = lru_map.popitem(last=False)
                lru_map[key] = slot
                lru_swaps += 1
            lru_window_misses.clear()
            lru_t_ctrl += (time.perf_counter() - t0) * 1e3

    out["policies"]["lru"] = {
        "overall_hit_rate": round(lru_total_h / lru_total_r, 5),
        "cold20_hit_rate": round(lru_cold_h / lru_cold_r, 5),
        "post_shift_hit_rate": round(lru_post_h / lru_post_r, 5),
        "hetero_step_ms": round(lru_hetero_ms / steps, 4),
        "total_swaps": lru_swaps,
        "warmstart_promotions": 0,
        "avg_control_ms": round(lru_t_ctrl / max(1, steps // 4), 4),
    }

    for label, policy, warmstart in (
        ("static", "static", False),
        ("ema_lfu", "ema_lfu", False),
        ("cost_aware", "cost_aware", False),
        ("cost_aware+warmstart", "cost_aware", True),
    ):
        spare = min(32, max(16, active_slots // 32))
        cfg = UnifiedCacheConfig(
            active_slots=active_slots,
            spare_slots=spare,
            policy=policy,
            prefill_warmstart=warmstart,
            update_interval=4,
            warmup_steps=0,
            max_swaps_per_window=spare,
            ema_tau_tokens=180.0,
            hysteresis_margin=0.05,
            evict_cooldown_windows=1,
            promote_cooldown_windows=1,
            critical_path_min_weight=0.05,
            prefill_warmstart_fraction=1.0,
        )
        seed_owners = [] if warmstart else uniform_seed_owners(range(num_layers), num_experts, active_slots)
        ctrl = CostAwareEMALFUController(
            cfg,
            range(num_layers),
            num_experts,
            active_slots=active_slots,
            spare_slots=spare,
            topk=topk,
            seed_owners=seed_owners,
        )
        if warmstart:
            for l in range(num_layers):
                cnt = np.bincount(prefill_ids[l].reshape(-1), minlength=num_experts)
                act = [(e, int(c)) for e, c in enumerate(cnt) if c > 0]
                promos = ctrl.plan_prefill_warmstart(l, act, int(cnt.sum()))
                ret = ctrl.commit(promos, from_prefill=True)
                if ret:
                    ctrl.recycle(ret)

        total_r = total_h = cold_r = cold_h = post_r = post_h = 0
        hetero_ms = 0.0
        accum = np.zeros((num_layers, num_experts + 2), dtype=np.int64)
        t_ctrl = 0.0

        for t, layer_ids in enumerate(traces):
            for l in range(num_layers):
                ids = layer_ids[l].reshape(-1)
                cnt = np.bincount(ids, minlength=num_experts)
                res = {e for (ll, e) in ctrl.owner_slot if ll == l}
                h = sum(int(cnt[e]) for e in res)
                r = int(ids.size)
                accum[l, :num_experts] += cnt
                accum[l, num_experts] += r
                accum[l, num_experts + 1] += h
                total_r += r
                total_h += h
                if t < 20:
                    cold_r += r
                    cold_h += h
                if t >= shift_step:
                    post_r += r
                    post_h += h
                nz = np.flatnonzero(cnt)
                ah = sum(1 for e in nz if int(e) in res)
                am = int(nz.size) - ah
                hetero_ms += layer_hetero_ms(am, ah)

            if (t + 1) % cfg.update_interval == 0:
                t0 = time.perf_counter()
                ctrl.observe_window(accum, steps_in_window=cfg.update_interval)
                accum.fill(0)
                plan = ctrl.plan()
                ret = ctrl.commit(plan)
                if ret:
                    ctrl.recycle(ret)
                t_ctrl += (time.perf_counter() - t0) * 1e3

        out["policies"][label] = {
            "overall_hit_rate": round(total_h / total_r, 5),
            "cold20_hit_rate": round(cold_h / cold_r, 5),
            "post_shift_hit_rate": round(post_h / post_r, 5),
            "hetero_step_ms": round(hetero_ms / steps, 4),
            "total_swaps": ctrl.replacements,
            "warmstart_promotions": ctrl.prefill_promotions,
            "avg_control_ms": round(t_ctrl / max(1, steps // cfg.update_interval), 4),
        }
    return out


def run_npu_hybrid_graph_microbench(model_dir: Path) -> dict | None:
    if not model_dir.is_dir():
        return None
    import torch
    import torch_npu  # noqa: F401
    import nanovllm_ext  # noqa: F401
    from safetensors import safe_open
    from moe_ascend_npu.offload.bridge import CPUBridge
    from moe_ascend_npu.offload.expert_cache import UnifiedG32ExpertPool
    from moe_ascend_npu.offload.hybrid_executor import HybridG32Executor
    from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import load_library

    torch.npu.set_device(0)
    load_library()
    cfg_json = json.loads((model_dir / "config.json").read_text())["text_config"]
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    H = int(cfg_json["hidden_size"])
    I = int(cfg_json["moe_intermediate_size"])
    limit = float(cfg_json["swiglu_limit"])
    E = 8
    engine = torch.classes.nanovllm.QuaRotG32MoE(E, H, I, 4, [], 16, limit)
    for e in range(E):
        parts = []
        for proj in ("w1", "w3", "w2"):
            for kind in ("weight", "scale"):
                name = f"layers.0.ffn.experts.{e}.{proj}.{kind}"
                with safe_open(model_dir / index[name], framework="pt") as f:
                    parts.append(f.get_tensor(name).view(torch.uint8).contiguous())
        engine.load_expert(e, *parts)

    pool = UnifiedG32ExpertPool(
        H, I, UnifiedCacheConfig(active_slots=6, spare_slots=2, policy="static"), device="npu:0", topk=6
    )
    pool.register_layer(0, engine, E)
    pool.initialize(seed_uniform=False, seed_owners=[(0, e) for e in range(6)])
    bridge = CPUBridge(engine)
    hybrid = HybridG32Executor(pool, 0, bridge, limit=limit)

    M, K = 5, 6  # DSpark verify block_size=5, topk=6!
    stream = torch.npu.Stream()
    x = torch.randn(M, H, dtype=torch.bfloat16, device="npu:0")
    ids = torch.tensor([[0, 1, 2, 3, 4, 5]] * M, dtype=torch.int32, device="npu:0")
    wts = torch.full((M, K), 0.25, dtype=torch.float32, device="npu:0")

    with torch.npu.stream(stream):
        hybrid.prepare(M, K, torch.bfloat16)
        _ = hybrid(x, ids, wts, track=True)
    stream.synchronize()

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g, stream=stream):
        _out = hybrid(x, ids, wts, track=True)
    stream.synchronize()

    ref = engine.forward(x.cpu(), ids.cpu(), wts.cpu()).bfloat16().double()
    timings = {}
    for case_name, table_vals in (
        ("0%_hit_cpu_only", [-1] * E),
        ("50%_hit_hybrid", [0, 1, 2, -1, -1, -1, -1, -1]),
        ("100%_hit_npu_only", [0, 1, 2, 3, 4, 5, -1, -1]),
    ):
        pool.slot_table[0].copy_(torch.tensor(table_vals, dtype=torch.int32, device="npu:0"))
        torch.npu.synchronize()
        with torch.npu.stream(stream):
            for _ in range(5):
                g.replay()
        torch.npu.synchronize()
        rel = float((_out.cpu().double() - ref).norm() / ref.norm().clamp_min(1e-20))
        assert rel < 0.01, (case_name, rel)
        iters = 30
        t0 = time.perf_counter()
        with torch.npu.stream(stream):
            for _ in range(iters):
                g.replay()
        torch.npu.synchronize()
        ms = (time.perf_counter() - t0) * 1e3 / iters
        timings[case_name] = round(ms, 4)
    pool.close()
    return {"model": str(model_dir), "shape": f"H={H},I={I},M={M},K={K}", "graph_replay_ms": timings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument(
        "--npu-bench-model",
        type=Path,
        default=Path("/mnt/models/DeepSeek-V4.1-Flash-1017-quarot-int4-g32"),
    )
    args = parser.parse_args()

    workloads = [
        run_trace_benchmark(
            name="DeepSeek-V4.1 (40L x 384E, top6, DSpark v=6, 8.33% cache = 1280 slots)",
            num_layers=40,
            num_experts=384,
            topk=6,
            active_slots=1280,
            verify_tokens=6,
            steps=160,
            shift_step=80,
            seed=41,
        ),
        run_trace_benchmark(
            name="Qwen3.8-Flash-Next (48L x 512E, top10, MTP v=4, 50.0% cache = 12288 slots)",
            num_layers=48,
            num_experts=512,
            topk=10,
            active_slots=12288,
            verify_tokens=4,
            steps=160,
            shift_step=80,
            seed=43,
        ),
        run_trace_benchmark(
            name="Qwen4-35B-A3B (40L x 256E, top8, MTP v=4, 20.0% cache = 2048 slots)",
            num_layers=40,
            num_experts=256,
            topk=8,
            active_slots=2048,
            verify_tokens=4,
            steps=160,
            shift_step=80,
            seed=42,
        ),
    ]
    for w in workloads:
        print(f"\n=== {w['workload']} ===")
        for label, m in w["policies"].items():
            print(
                f"  {label:22s} | hit={100*m['overall_hit_rate']:5.2f}% "
                f"| cold20={100*m['cold20_hit_rate']:5.2f}% "
                f"| post_shift={100*m['post_shift_hit_rate']:5.2f}% "
                f"| hetero_step={m['hetero_step_ms']:5.2f} ms "
                f"| swaps={m['total_swaps']:4d} | ctrl={m['avg_control_ms']:.3f} ms"
            )

    npu_res = run_npu_hybrid_graph_microbench(args.npu_bench_model)
    if npu_res is not None:
        print(f"\n=== Real Ascend 910B3 NPUGraph Single-Layer Microbenchmark ({npu_res['shape']}) ===")
        for k, v in npu_res["graph_replay_ms"].items():
            print(f"  {k:22s}: {v:.3f} ms / layer")

    if args.json_out:
        args.json_out.write_text(json.dumps({"workloads": workloads, "npu_microbench": npu_res}, indent=2))


if __name__ == "__main__":
    main()
