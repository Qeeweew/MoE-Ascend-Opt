"""Unit, end-to-end hybrid, NPU Graph replay, and microbenchmark suite for g32_cache operators."""

import argparse
import math
import os
from pathlib import Path
import time

import torch
import torch_npu  # noqa: F401


def reference_route_split(topk_ids, slot_table, valid_tokens, capacity):
    m, k = topk_ids.shape
    e_cnt = slot_table.shape[0]
    vt = m if valid_tokens is None else max(0, min(m, int(valid_tokens)))
    miss_ids = torch.full((m, k), -1, dtype=torch.int32)
    hist_delta = torch.zeros(e_cnt + 2, dtype=torch.int64)
    exp_lists = [[] for _ in range(e_cnt)]
    for tok in range(vt):
        for j in range(k):
            e = int(topk_ids[tok, j].item())
            if 0 <= e < e_cnt:
                hist_delta[e] += 1
                s = int(slot_table[e].item()) if capacity > 0 else -1
                if 0 <= s < capacity:
                    exp_lists[e].append((tok, tok * k + j))
                else:
                    miss_ids[tok, j] = e
    meta = torch.zeros(4 * (capacity + 1), dtype=torch.int32)
    meta[3] = 1
    hit_order = []
    hit_route_idx = []
    active = 0
    offset = 0
    for e in range(e_cnt):
        rows = exp_lists[e]
        if rows:
            s = int(slot_table[e].item())
            base = 4 * (1 + active)
            meta[base + 0] = s
            meta[base + 1] = offset
            meta[base + 2] = len(rows)
            meta[base + 3] = 0
            for tok, ridx in rows:
                hit_order.append(tok)
                hit_route_idx.append(ridx)
            active += 1
            offset += len(rows)
    meta[0] = active
    meta[1] = offset
    hist_delta[e_cnt] = vt
    hist_delta[e_cnt + 1] = offset
    return meta, torch.tensor(hit_order, dtype=torch.int32), torch.tensor(hit_route_idx, dtype=torch.int32), miss_ids, hist_delta


def test_route_split_unit(ops):
    rng = torch.Generator().manual_seed(42)
    configs = [
        # (M, K, E, cap, valid_toks, hit_prob, track)
        (0, 6, 384, 64, None, 0.5, True),
        (1, 6, 384, 0, None, 0.0, True),
        (1, 6, 384, 64, None, 0.5, True),
        (1, 8, 256, 256, None, 1.0, True),
        (4, 8, 256, 64, 2, 0.5, True),
        (6, 6, 384, 128, 0, 0.5, True),
        (8, 10, 512, 128, -3, 0.75, True),
        (8, 10, 512, 128, 20, 0.75, True),
        (16, 8, 256, 64, 11, 0.25, False),
        (128, 6, 384, 128, 97, 0.5, True),
        (819, 10, 512, 512, 700, 0.6, True),
    ]
    for m, k, e_cnt, cap, vt, hit_prob, track in configs:
        topk_cpu = torch.randint(0, e_cnt, (m, k), dtype=torch.int32, generator=rng)
        if m > 0:
            # Inject duplicates, -1 masked, and out-of-range ids
            topk_cpu[0, 0] = 3
            if k > 1:
                topk_cpu[0, 1] = 3
            if m > 1:
                topk_cpu[-1, -1] = -1
        slot_cpu = torch.full((e_cnt,), -1, dtype=torch.int32)
        if cap > 0 and hit_prob > 0.0:
            num_resident = min(cap, max(1, int(round(e_cnt * hit_prob))))
            perm = torch.randperm(e_cnt, generator=rng)[:num_resident]
            slot_cpu[perm] = torch.arange(num_resident, dtype=torch.int32)

        topk_d = topk_cpu.npu()
        slot_d = slot_cpu.npu()
        vt_d = None if vt is None else torch.tensor([vt], dtype=torch.int32, device="npu")
        hit_meta = torch.full((4 * (cap + 1),), 777, dtype=torch.int32, device="npu")
        hit_order = torch.full((m * k,), -99, dtype=torch.int32, device="npu")
        hit_route_idx = torch.full((m * k,), -99, dtype=torch.int32, device="npu")
        miss_ids = torch.full((m, k), 999, dtype=torch.int32, device="npu")
        hist_init = torch.arange(e_cnt + 2, dtype=torch.int64)
        hist_d = hist_init.npu() if track else None

        ops.g32_cache_route_split(
            topk_d, slot_d, vt_d, hit_meta, hit_order, hit_route_idx, miss_ids, hist_d, cap, track
        )
        torch.npu.synchronize()

        ref_meta, ref_order, ref_ridx, ref_miss, ref_hdelta = reference_route_split(
            topk_cpu, slot_cpu, vt, cap
        )
        total_hits = int(ref_meta[1].item())
        active_groups = int(ref_meta[0].item())
        live_words = (active_groups + 1) * 4
        assert torch.equal(hit_meta.cpu()[:live_words], ref_meta[:live_words]), (
            m, k, e_cnt, cap, vt, hit_meta.cpu()[:16], ref_meta[:16]
        )
        assert torch.equal(miss_ids.cpu(), ref_miss), (m, k, e_cnt, cap, vt)
        if total_hits > 0:
            assert torch.equal(hit_order.cpu()[:total_hits], ref_order)
            assert torch.equal(hit_route_idx.cpu()[:total_hits], ref_ridx)
        # Canary check beyond total_hits
        if total_hits < m * k:
            assert (hit_order.cpu()[total_hits:] == -99).all()
            assert (hit_route_idx.cpu()[total_hits:] == -99).all()
        if track:
            assert torch.equal(hist_d.cpu(), hist_init + ref_hdelta)
            # Call a second time with track=False passing hist_d -> must NOT modify histogram!
            ops.g32_cache_route_split(
                topk_d, slot_d, vt_d, hit_meta, hit_order, hit_route_idx, miss_ids, hist_d, cap, False
            )
            torch.npu.synchronize()
            assert torch.equal(hist_d.cpu(), hist_init + ref_hdelta)
    print("PASS g32_cache_route_split unit tests (all M/K/E/cap/valid_tokens/histogram cases)", flush=True)


def test_gather_and_combine_unit(ops):
    rng = torch.Generator().manual_seed(123)
    stream = torch.npu.Stream()
    for h in (2048, 2560, 5120):
        shapes = [
            (1, 6, 0), (1, 6, 1), (1, 6, 3), (1, 6, 6),
            (2, 6, 7), (3, 6, 11), (4, 6, 15), (5, 6, 19), (6, 6, 0), (6, 6, 18), (6, 6, 36),
            (1, 8, 5), (4, 8, 17), (16, 10, 83), (64, 8, 257), (128, 10, 911),
        ]
        for m, k, live in shapes:
            cap = m * k
            qx_cpu = torch.randint(-127, 128, (m, h), dtype=torch.int8, generator=rng)
            sc_cpu = torch.rand(m, dtype=torch.float32, generator=rng) + 0.01
            order_cpu = torch.randint(0, m, (cap,), dtype=torch.int32, generator=rng)
            ridx_cpu = torch.randint(0, m * k, (cap,), dtype=torch.int32, generator=rng)
            meta_cpu = torch.tensor([1, live, 0, 1], dtype=torch.int32)

            with torch.npu.stream(stream):
                qx_d = qx_cpu.npu()
                sc_d = sc_cpu.npu()
                order_d = order_cpu.npu()
                ridx_d = ridx_cpu.npu()
                meta_d = meta_cpu.npu()
                out_qx = torch.full((cap, h), -128, dtype=torch.int8, device="npu")
                out_sc = torch.full((cap,), -7.5, dtype=torch.float32, device="npu")

                ops.g32_cache_gather_qint8(qx_d, sc_d, order_d, meta_d, out_qx, out_sc)
            stream.synchronize()

            if live > 0:
                idx = order_cpu[:live].long()
                assert torch.equal(out_qx.cpu()[:live], qx_cpu[idx]), (h, m, live)
                assert torch.equal(out_sc.cpu()[:live], sc_cpu[idx]), (h, m, live)
            if live < cap:
                assert (out_qx.cpu()[live:] == -128).all()
                assert (out_sc.cpu()[live:] == -7.5).all()

            # Test weighted_combine for bf16, fp16, and fp32 inputs -> bf16 and fp32 outputs
            # (always starting from stale non-zero out_hit to verify zero-hit/overwrite handling!)
            weights_cpu = torch.randn((m, k), dtype=torch.float32, generator=rng)
            w_flat = weights_cpu.flatten()
            with torch.npu.stream(stream):
                weights_d = weights_cpu.npu()
            for in_dtype in (torch.bfloat16, torch.float16, torch.float32):
                hit_y_cpu = torch.randn((cap, h), dtype=in_dtype, generator=rng)
                ref = torch.zeros((m, h), dtype=torch.float32)
                for r in range(live):
                    tok = int(order_cpu[r].item())
                    w = float(w_flat[int(ridx_cpu[r].item())].item())
                    ref[tok] += hit_y_cpu[r].float() * w

                with torch.npu.stream(stream):
                    hit_y_d = hit_y_cpu.npu()
                    for out_dtype in (torch.bfloat16, torch.float32):
                        out_hit = torch.full((m, h), 123.0, dtype=out_dtype, device="npu")
                        ops.g32_cache_weighted_combine(hit_y_d, weights_d, order_d, ridx_d, meta_d, out_hit)
                        stream.synchronize()
                        got = out_hit.cpu().float()
                        expected = ref.bfloat16().float() if out_dtype == torch.bfloat16 else ref
                        if live == 0:
                            assert got.count_nonzero() == 0, (h, m, in_dtype, out_dtype)
                        else:
                            max_err = (got - expected).abs().max().item()
                            rel = float((got - expected).norm() / expected.norm().clamp_min(1e-20))
                            assert rel < (5e-3 if out_dtype == torch.bfloat16 else 1e-5), (
                                h, m, live, in_dtype, out_dtype, rel, max_err
                            )
    print(
        "PASS g32_cache_gather_qint8 & g32_cache_weighted_combine unit tests "
        "(BF16/FP16/FP32 in -> BF16/FP32 out, non-default stream)",
        flush=True,
    )


def test_route_split_dsv41_gather_fp16_combine(ops):
    from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import load_library as load_dsv41

    dsv41 = load_dsv41()
    rng = torch.Generator().manual_seed(20261207)
    stream = torch.npu.Stream()

    # 1. Eager roundtrip: g32_cache_route_split -> dsv41::route_gather (BF16->FP16) -> g32_cache_weighted_combine (FP16->BF16/FP32)
    eager_configs = [
        # (name, H, E, cap, K, M_list)
        ("DSV4.1-Flash", 5120, 384, 128, 6, (1, 2, 3, 4, 5, 6, 8)),
        ("Qwen4-35B-A3B", 2048, 256, 64, 8, (1, 4)),
        ("Qwen3.8-Flash-Next", 2560, 512, 128, 10, (1, 4)),
    ]
    for name, h, e_cnt, cap, k, m_list in eager_configs:
        for m in m_list:
            slots = m * k
            scenarios = [
                ("0pct_hit", m, 0.0),
                ("partial_hit", m, 0.5),
                ("100pct_hit", m, 1.0),
                ("padded_vt0", 0, 0.5),
            ]
            if m > 1:
                scenarios.append(("padded_vt_half", max(1, m // 2), 0.75))

            for tag, vt, hit_frac in scenarios:
                x_cpu = torch.randn((m, h), dtype=torch.bfloat16, generator=rng)
                w_cpu = torch.randn((m, k), dtype=torch.float32, generator=rng)
                slot_cpu = torch.full((e_cnt,), -1, dtype=torch.int32)
                if hit_frac > 0.0:
                    slot_cpu[:cap] = torch.arange(cap, dtype=torch.int32)
                ids_cpu = torch.empty((m, k), dtype=torch.int32)
                n_hit = int(round(k * hit_frac))
                for tok in range(m):
                    # Ensure mixed hit counts (including a 0-hit token on partial_hit when m > 1)
                    tok_hits = 0 if (tag == "partial_hit" and m > 1 and tok == m - 1) else n_hit
                    for j in range(k):
                        if j < tok_hits:
                            ids_cpu[tok, j] = (tok * k + j) % cap
                        else:
                            ids_cpu[tok, j] = cap + ((tok * k + j) % (e_cnt - cap))

                ref_meta, ref_order, ref_ridx, ref_miss, _ = reference_route_split(
                    ids_cpu, slot_cpu, vt, cap
                )
                live = int(ref_meta[1].item())

                with torch.npu.stream(stream):
                    x_d = x_cpu.npu()
                    w_d = w_cpu.npu()
                    ids_d = ids_cpu.npu()
                    slot_d = slot_cpu.npu()
                    vt_d = torch.tensor([vt], dtype=torch.int32, device="npu")
                    hit_meta = torch.full((4 * (cap + 1),), 777, dtype=torch.int32, device="npu")
                    hit_order = torch.full((slots,), -99, dtype=torch.int32, device="npu")
                    hit_route_idx = torch.full((slots,), -99, dtype=torch.int32, device="npu")
                    miss_ids = torch.full((m, k), 999, dtype=torch.int32, device="npu")
                    hist = torch.zeros(e_cnt + 2, dtype=torch.int64, device="npu")
                    sorted_x_fp16 = torch.full((slots, h), -77.0, dtype=torch.float16, device="npu")
                    dummy_inverse = torch.full((slots,), -88, dtype=torch.int32, device="npu")

                    ops.g32_cache_route_split(
                        ids_d, slot_d, vt_d, hit_meta, hit_order, hit_route_idx,
                        miss_ids, hist, cap, True,
                    )
                    dsv41.route_gather(x_d, hit_route_idx, hit_meta, sorted_x_fp16, dummy_inverse, k)
                stream.synchronize()

                assert torch.equal(miss_ids.cpu(), ref_miss), (name, m, tag)
                got_sorted = sorted_x_fp16.cpu()
                got_inv = dummy_inverse.cpu()
                if live > 0:
                    exp_sorted = x_cpu[ref_order.long()].float().to(torch.float16)
                    assert torch.equal(got_sorted[:live], exp_sorted), (
                        name, m, tag, (got_sorted[:live].float() - exp_sorted.float()).abs().max().item()
                    )
                    for pos in range(live):
                        ridx = int(ref_ridx[pos].item())
                        assert int(got_inv[ridx].item()) == pos, (name, m, tag, pos, ridx, got_inv[ridx].item())
                if live < slots:
                    assert (got_sorted[live:] == torch.tensor(-77.0, dtype=torch.float16)).all(), (name, m, tag)
                hit_set = set(int(r) for r in ref_ridx.tolist())
                for sidx in range(slots):
                    if sidx not in hit_set:
                        assert int(got_inv[sidx].item()) == -88, (name, m, tag, sidx, got_inv[sidx].item())

                # Distinct per-row FP16 expert output simulation + combine (FP16 -> BF16 & FP16 -> FP32)
                row_scale = torch.linspace(0.5, 1.5, slots, dtype=torch.float32).unsqueeze(1)
                row_bias = torch.linspace(-0.25, 0.25, slots, dtype=torch.float32).unsqueeze(1)
                hit_y_fp16_cpu = torch.full((slots, h), 99.0, dtype=torch.float16)
                ref_comb = torch.zeros((m, h), dtype=torch.float32)
                w_flat = w_cpu.flatten()
                if live > 0:
                    hit_y_fp16_cpu[:live] = (
                        got_sorted[:live].float() * row_scale[:live] + row_bias[:live]
                    ).to(torch.float16)
                    for pos in range(live):
                        tok = int(ref_order[pos].item())
                        w = float(w_flat[int(ref_ridx[pos].item())].item())
                        ref_comb[tok] += hit_y_fp16_cpu[pos].float() * w

                with torch.npu.stream(stream):
                    hit_y_d = hit_y_fp16_cpu.npu()
                    for out_dtype in (torch.bfloat16, torch.float32):
                        out_hit = torch.full((m, h), 123.0, dtype=out_dtype, device="npu")
                        ops.g32_cache_weighted_combine(
                            hit_y_d, w_d, hit_order, hit_route_idx, hit_meta, out_hit
                        )
                        stream.synchronize()
                        got_out = out_hit.cpu().float()
                        expected = ref_comb.bfloat16().float() if out_dtype == torch.bfloat16 else ref_comb
                        if live == 0:
                            assert got_out.count_nonzero() == 0, (name, m, tag, out_dtype)
                        else:
                            if vt < m:
                                assert got_out[vt:].count_nonzero() == 0, (name, m, tag, out_dtype)
                            rel = float((got_out - expected).norm() / expected.norm().clamp_min(1e-20))
                            assert rel < (5e-3 if out_dtype == torch.bfloat16 else 1e-5), (
                                name, m, tag, out_dtype, rel
                            )
    print(
        "PASS eager route_split -> dsv41::route_gather (BF16->FP16) -> weighted_combine "
        "(FP16->BF16/FP32) across DSV4.1/Qwen4/Qwen3.8",
        flush=True,
    )

    # 2. NPUGraph capture & replay for route_split -> dsv41::route_gather -> weighted_combine (FP16->BF16 & FP16->FP32)
    h, e_cnt, cap, k = 5120, 384, 128, 6
    for m_cap in (1, 6):
        slots = m_cap * k
        x_d = torch.randn((m_cap, h), dtype=torch.bfloat16, generator=rng).npu()
        ids_d = torch.randint(0, e_cnt, (m_cap, k), dtype=torch.int32, generator=rng).npu()
        w_d = torch.randn((m_cap, k), dtype=torch.float32, generator=rng).npu()
        slot_d = torch.full((e_cnt,), -1, dtype=torch.int32, device="npu")
        slot_d[:cap] = torch.arange(cap, dtype=torch.int32, device="npu")
        vt_d = torch.tensor([m_cap], dtype=torch.int32, device="npu")
        hit_meta = torch.zeros(4 * (cap + 1), dtype=torch.int32, device="npu")
        hit_order = torch.zeros(slots, dtype=torch.int32, device="npu")
        hit_route_idx = torch.zeros(slots, dtype=torch.int32, device="npu")
        miss_ids = torch.full((m_cap, k), -1, dtype=torch.int32, device="npu")
        hist = torch.zeros(e_cnt + 2, dtype=torch.int64, device="npu")
        sorted_x_fp16 = torch.empty((slots, h), dtype=torch.float16, device="npu")
        dummy_inverse = torch.empty((slots,), dtype=torch.int32, device="npu")
        out_bf16 = torch.empty((m_cap, h), dtype=torch.bfloat16, device="npu")
        out_fp32 = torch.empty((m_cap, h), dtype=torch.float32, device="npu")

        # Precompile before Graph capture
        ops.precompile_g32_cache(-1, True, True, True)
        dsv41.prepare_route_gather(x_d, hit_route_idx, hit_meta, sorted_x_fp16, dummy_inverse, k)

        def graph_step():
            ops.g32_cache_route_split(
                ids_d, slot_d, vt_d, hit_meta, hit_order, hit_route_idx,
                miss_ids, hist, cap, True,
            )
            dsv41.route_gather(x_d, hit_route_idx, hit_meta, sorted_x_fp16, dummy_inverse, k)
            ops.g32_cache_weighted_combine(
                sorted_x_fp16, w_d, hit_order, hit_route_idx, hit_meta, out_bf16
            )
            ops.g32_cache_weighted_combine(
                sorted_x_fp16, w_d, hit_order, hit_route_idx, hit_meta, out_fp32
            )

        # Warmup once on stream
        with torch.npu.stream(stream):
            graph_step()
        stream.synchronize()

        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            graph_step()
        stream.synchronize()

        hist.zero_()
        expected_hist = torch.zeros(e_cnt + 2, dtype=torch.int64)
        replay_cases = [
            ("0pct_hit", m_cap, 0.0, False),
            ("100pct_hit", m_cap, 1.0, False),
            ("partial_hit", m_cap, 0.5, False),
            ("padded_vt1_100pct", 1, 1.0, True),
            ("padded_vt_mid_perm", max(1, m_cap // 2), 0.6, True),
            ("padded_vt0", 0, 1.0, False),
            ("100pct_hit_post_zero", m_cap, 1.0, True),
        ]
        for r_idx, (r_tag, vt, hit_frac, permute) in enumerate(replay_cases):
            x_cpu = torch.randn((m_cap, h), dtype=torch.bfloat16, generator=rng)
            w_cpu = torch.randn((m_cap, k), dtype=torch.float32, generator=rng)
            slot_cpu = torch.full((e_cnt,), -1, dtype=torch.int32)
            if hit_frac > 0.0:
                if permute:
                    perm = torch.randperm(e_cnt, generator=rng)[:cap]
                    slot_cpu[perm] = torch.arange(cap, dtype=torch.int32)
                    resident = perm.tolist()
                    non_resident = [e for e in range(e_cnt) if int(slot_cpu[e].item()) < 0]
                else:
                    slot_cpu[:cap] = torch.arange(cap, dtype=torch.int32)
                    resident = list(range(cap))
                    non_resident = list(range(cap, e_cnt))
            else:
                resident = []
                non_resident = list(range(e_cnt))

            ids_cpu = torch.empty((m_cap, k), dtype=torch.int32)
            n_hit = int(round(k * hit_frac)) if resident else 0
            for tok in range(m_cap):
                tok_hits = 0 if (r_tag == "partial_hit" and m_cap > 1 and tok == m_cap - 1) else n_hit
                for j in range(k):
                    if j < tok_hits and resident:
                        ids_cpu[tok, j] = resident[(tok * k + j + r_idx) % len(resident)]
                    else:
                        ids_cpu[tok, j] = non_resident[(tok * k + j + r_idx) % len(non_resident)]

            x_d.copy_(x_cpu)
            ids_d.copy_(ids_cpu)
            w_d.copy_(w_cpu)
            slot_d.copy_(slot_cpu)
            vt_d.fill_(vt)
            out_bf16.fill_(77.0)
            out_fp32.fill_(77.0)
            torch.npu.synchronize()

            graph.replay()
            torch.npu.synchronize()

            ref_meta, ref_order, ref_ridx, ref_miss, ref_hdelta = reference_route_split(
                ids_cpu, slot_cpu, vt, cap
            )
            live = int(ref_meta[1].item())
            expected_hist += ref_hdelta
            assert torch.equal(hist.cpu(), expected_hist), (m_cap, r_tag)
            assert torch.equal(miss_ids.cpu(), ref_miss), (m_cap, r_tag)

            if live > 0:
                exp_sorted = x_cpu[ref_order.long()].float().to(torch.float16)
                assert torch.equal(sorted_x_fp16.cpu()[:live], exp_sorted), (m_cap, r_tag)
                inv_cpu = dummy_inverse.cpu()
                for pos in range(live):
                    assert int(inv_cpu[int(ref_ridx[pos].item())].item()) == pos, (m_cap, r_tag, pos)

            ref_comb = torch.zeros((m_cap, h), dtype=torch.float32)
            w_flat = w_cpu.flatten()
            for pos in range(live):
                tok = int(ref_order[pos].item())
                w = float(w_flat[int(ref_ridx[pos].item())].item())
                ref_comb[tok] += x_cpu[tok].float().to(torch.float16).float() * w

            got_bf16 = out_bf16.cpu().float()
            got_fp32 = out_fp32.cpu().float()
            if live == 0:
                assert got_bf16.count_nonzero() == 0, (m_cap, r_tag)
                assert got_fp32.count_nonzero() == 0, (m_cap, r_tag)
            else:
                if vt < m_cap:
                    assert got_bf16[vt:].count_nonzero() == 0, (m_cap, r_tag)
                    assert got_fp32[vt:].count_nonzero() == 0, (m_cap, r_tag)
                exp_bf16 = ref_comb.bfloat16().float()
                rel_bf16 = float((got_bf16 - exp_bf16).norm() / exp_bf16.norm().clamp_min(1e-20))
                rel_fp32 = float((got_fp32 - ref_comb).norm() / ref_comb.norm().clamp_min(1e-20))
                assert rel_bf16 < 5e-3, (m_cap, r_tag, rel_bf16)
                assert rel_fp32 < 1e-5, (m_cap, r_tag, rel_fp32)
    print(
        "PASS NPUGraph capture & 7-case replay for route_split -> dsv41::route_gather -> "
        "weighted_combine (FP16->BF16/FP32, DSV4.1 H=5120 M_cap=1,6)",
        flush=True,
    )


def make_g32_fixtures(h, i, count, seed=31):
    gen = torch.Generator().manual_seed(seed)
    experts = []
    for e in range(count):
        parts = []
        for n, k in ((i, h), (i, h), (h, i)):
            w = torch.randint(256, (n, k // 2), dtype=torch.uint8, generator=gen)
            idx = torch.randint(31, (n, k // 32), generator=gen)
            factors = torch.where(idx < 15, idx - 15, idx - 14).to(torch.int8).view(torch.uint8)
            signs = torch.where((torch.arange(n) + e) % 2 == 0, 1.0, -1.0)
            unit = (torch.linspace(0.0006 + 0.0001 * (e % 7), 0.0018 + 0.0001 * (e % 7), n) * signs).view(torch.uint8).reshape(n, 4)
            parts.extend((w, torch.cat((factors, unit), 1)))
        experts.append(parts)
    return experts


def pack_cache_slots(cpu_engine, expert_ids, device="npu"):
    layout = cpu_engine.packed_layout()
    total = sum(layout)
    cap = len(expert_ids)
    w13_c = torch.empty((cap, layout[0]), dtype=torch.uint8, device=device)
    w13_f = torch.empty((cap, layout[1]), dtype=torch.uint8, device=device)
    w13_u = torch.empty((cap, layout[2] // 4), dtype=torch.float32, device=device)
    w2_c = torch.empty((cap, layout[3]), dtype=torch.uint8, device=device)
    w2_f = torch.empty((cap, layout[4]), dtype=torch.uint8, device=device)
    w2_u = torch.empty((cap, layout[5] // 4), dtype=torch.float32, device=device)
    tmp = torch.empty(total, dtype=torch.uint8)
    for slot, eid in enumerate(expert_ids):
        cpu_engine.copy_expert_packed_npu(eid, tmp)
        wc, wf, wu, dc, df, du = tmp.split(layout)
        w13_c[slot].copy_(wc)
        w13_f[slot].copy_(wf)
        w13_u[slot].copy_(wu.view(torch.float32))
        w2_c[slot].copy_(dc)
        w2_f[slot].copy_(df)
        w2_u[slot].copy_(du.view(torch.float32))
    return (w13_c, w13_f, w13_u), (w2_c, w2_f, w2_u)


def test_hybrid_e2e_and_graph(ops, name, e_cnt, cap, h, i, k, limit, mid_hadamard=32, threads=4):
    from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import load_library as load_dsv41

    dsv41 = load_dsv41()
    swiglu_limit = float(limit) if (math.isfinite(limit) and limit > 0.0) else 3.4e38
    clipped = math.isfinite(limit) and limit > 0.0

    fixtures = make_g32_fixtures(h, i, e_cnt, seed=500 + i + mid_hadamard)
    cpu_engine = torch.classes.nanovllm.QuaRotG32MoE(e_cnt, h, i, 4, [], threads, limit, True, True, mid_hadamard)
    for e, parts in enumerate(fixtures):
        cpu_engine.load_expert(e, *parts)

    resident_experts = list(range(cap))
    w13, w2 = pack_cache_slots(cpu_engine, resident_experts)

    # Precompile all NPU kernels before any Graph capture
    ops.precompile_g32_cache()
    dsv41.precompile_h32_quant(h, True, False)
    if mid_hadamard == 32:
        dsv41.precompile_h32_quant(i, True, True)
    else:
        dsv41.precompile_h32_quant(i, True, True, mid_hadamard)
    dsv41.precompile_grouped_gemm("int4_g32", h, 2 * i)
    dsv41.precompile_swiglu_h32_quant(i, True, True, clipped, mid_hadamard)
    dsv41.precompile_grouped_gemm("int4_g32", i, h)
    scratch1_bytes = dsv41.int4_g32_a8_scratch(h, 2 * i, 0)
    scratch2_bytes = dsv41.int4_g32_a8_scratch(i, h, 0)
    scratch1 = torch.empty(scratch1_bytes, dtype=torch.uint8, device="npu")
    scratch2 = torch.empty(scratch2_bytes, dtype=torch.uint8, device="npu")

    stream = torch.npu.Stream()
    cb_mgr = torch.classes.nanovllm.NpuCallbackManager(int(stream.npu_stream), 0)

    def make_buffers(m):
        slots = m * k
        return {
            "x": torch.empty((m, h), dtype=torch.bfloat16, device="npu"),
            "topk_ids": torch.empty((m, k), dtype=torch.int32, device="npu"),
            "topk_weights": torch.empty((m, k), dtype=torch.float32, device="npu"),
            "slot_table": torch.full((e_cnt,), -1, dtype=torch.int32, device="npu"),
            "valid_tokens": torch.tensor([m], dtype=torch.int32, device="npu"),
            "hit_meta": torch.zeros(4 * (cap + 1), dtype=torch.int32, device="npu"),
            "hit_order": torch.zeros(slots, dtype=torch.int32, device="npu"),
            "hit_route_idx": torch.zeros(slots, dtype=torch.int32, device="npu"),
            "miss_ids": torch.full((m, k), -1, dtype=torch.int32, device="npu"),
            "histogram": torch.zeros(e_cnt + 2, dtype=torch.int64, device="npu"),
            "qx": torch.empty((m, h), dtype=torch.int8, device="npu"),
            "sx": torch.empty((m,), dtype=torch.float32, device="npu"),
            "hit_qx": torch.empty((slots, h), dtype=torch.int8, device="npu"),
            "hit_sx": torch.empty((slots,), dtype=torch.float32, device="npu"),
            "hit_gu": torch.empty((slots, 2 * i), dtype=torch.bfloat16, device="npu"),
            "hit_mid": torch.empty((slots, i), dtype=torch.bfloat16, device="npu"),
            "hit_qmid": torch.empty((slots, i), dtype=torch.int8, device="npu"),
            "hit_smid": torch.empty((slots,), dtype=torch.float32, device="npu"),
            "hit_y": torch.empty((slots, h), dtype=torch.bfloat16, device="npu"),
            "out_hit": torch.empty((m, h), dtype=torch.float32, device="npu"),
            "cpu_out": torch.empty((m, h), dtype=torch.float32, device="npu"),
            "final_out": torch.empty((m, h), dtype=torch.bfloat16, device="npu"),
            "cpu_ctx": torch.classes.nanovllm.MXFP4MoEContext(cpu_engine, m, k, 1),
        }

    def run_hybrid_step(b, track=True, fused_swiglu=False):
        ops.g32_cache_route_split(
            b["topk_ids"], b["slot_table"], b["valid_tokens"],
            b["hit_meta"], b["hit_order"], b["hit_route_idx"],
            b["miss_ids"], b["histogram"], cap, track,
        )
        # Launch CPU miss branch async right after route_split!
        torch.ops.nanovllm.mxfp4_moe_npu_start(b["x"], b["miss_ids"], b["topk_weights"], b["cpu_ctx"])
        # NPU 1C2V hit branch (overlapped with CPU!)
        dsv41.h32_quant(b["x"], b["qx"], b["sx"], False, None)
        ops.g32_cache_gather_qint8(b["qx"], b["sx"], b["hit_order"], b["hit_meta"], b["hit_qx"], b["hit_sx"])
        dsv41.int4_g32_a8(b["hit_qx"], w13[0], w13[1], w13[2], b["hit_sx"], b["hit_meta"], b["hit_gu"], scratch1, False)
        if fused_swiglu:
            dsv41.swiglu_h32_quant(b["hit_gu"], b["hit_qmid"], b["hit_smid"], swiglu_limit, b["hit_meta"][1:2], True, mid_hadamard)
        else:
            dsv41.swiglu(b["hit_gu"], b["hit_gu"], b["hit_meta"][1:2], b["hit_mid"], swiglu_limit, True)
            dsv41.h32_quant(b["hit_mid"], b["hit_qmid"], b["hit_smid"], True, b["hit_meta"][1:2], mid_hadamard)
        dsv41.int4_g32_a8(b["hit_qmid"], w2[0], w2[1], w2[2], b["hit_smid"], b["hit_meta"], b["hit_y"], scratch2, False)
        ops.g32_cache_weighted_combine(b["hit_y"], b["topk_weights"], b["hit_order"], b["hit_route_idx"], b["hit_meta"], b["out_hit"])
        # Join CPU miss branch & sum
        torch.ops.nanovllm.mxfp4_moe_npu_wait_out(b["cpu_out"], b["cpu_ctx"])
        b["final_out"].copy_((b["out_hit"] + b["cpu_out"]).to(torch.bfloat16))

    rng = torch.Generator().manual_seed(2026 + i)
    # 1. Eager parity across M = 1, 4, 6, 8, 16 and hit rates = 0%, 25%, 50%, 75%, 100%
    for m in (1, 4, 6, 8, 16):
        b = make_buffers(m)
        for hit_rate in (0.0, 0.25, 0.5, 0.75, 1.0):
            x_cpu = torch.randn((m, h), dtype=torch.bfloat16, generator=rng)
            w_cpu = torch.rand((m, k), dtype=torch.float32, generator=rng)
            # Construct topk_ids with controlled hit rate against resident_experts [0..cap-1]
            ids_cpu = torch.empty((m, k), dtype=torch.int32)
            slot_cpu = torch.full((e_cnt,), -1, dtype=torch.int32)
            for s, eid in enumerate(resident_experts):
                slot_cpu[eid] = s
            n_hit_per_tok = int(round(k * hit_rate))
            for tok in range(m):
                for j in range(k):
                    if j < n_hit_per_tok:
                        ids_cpu[tok, j] = resident_experts[(tok * k + j) % cap]
                    else:
                        ids_cpu[tok, j] = cap + ((tok * k + j) % (e_cnt - cap))

            b["x"].copy_(x_cpu)
            b["topk_ids"].copy_(ids_cpu)
            b["topk_weights"].copy_(w_cpu)
            b["slot_table"].copy_(slot_cpu)
            b["valid_tokens"].fill_(m)
            b["histogram"].zero_()
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                run_hybrid_step(b, track=True)
            stream.synchronize()

            ref_cpu = cpu_engine.forward(x_cpu, ids_cpu, w_cpu).bfloat16().float()
            actual = b["final_out"].cpu().float()
            assert torch.isfinite(actual).all(), (name, m, hit_rate)
            rel = float((actual - ref_cpu).norm() / ref_cpu.norm().clamp_min(1e-20))
            assert rel < 1e-3, f"{name} eager M={m} hit={hit_rate}: rel_l2={rel}"
            assert int(b["histogram"][-2].item()) == m
            assert int(b["histogram"][-1].item()) == m * n_hit_per_tok
    with torch.npu.stream(stream):
        run_hybrid_step(b, track=False, fused_swiglu=True)
    stream.synchronize()
    fused_rel = float((b["final_out"].cpu().float() - ref_cpu).norm() / ref_cpu.norm().clamp_min(1e-20))
    assert fused_rel < 1e-2, (name, fused_rel)
    print(f"PASS {name} ({h},{i}) eager hybrid Hit(NPU 1C2V) + Miss(CPU) across M=1,4,6,8,16 & hit=0..100% (exact_rel<1e-3, fused_rel={fused_rel:.4g})", flush=True)

    # 2. Captured NPU Graph with LIVE slot_table + valid_tokens_buf updates between replays!
    m_cap = 8
    gb = make_buffers(m_cap)
    # Warmup once on stream (including swiglu_h32_quant JIT!)
    gb["x"].copy_(torch.randn((m_cap, h), dtype=torch.bfloat16, generator=rng))
    gb["topk_ids"].copy_(torch.randint(0, e_cnt, (m_cap, k), dtype=torch.int32, generator=rng))
    gb["topk_weights"].copy_(torch.rand((m_cap, k), dtype=torch.float32, generator=rng))
    slot_init = torch.full((e_cnt,), -1, dtype=torch.int32)
    for s, eid in enumerate(resident_experts):
        slot_init[eid] = s
    gb["slot_table"].copy_(slot_init)
    gb["valid_tokens"].fill_(m_cap)
    with torch.npu.stream(stream):
        run_hybrid_step(gb, track=True)
    stream.synchronize()

    # Capture ONE Graph!
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        run_hybrid_step(gb, track=True)
    stream.synchronize()

    # Reset histogram and replay 5 times with dynamically mutated slot_table & valid_tokens_buf!
    gb["histogram"].zero_()
    expected_hist = torch.zeros(e_cnt + 2, dtype=torch.int64)
    replay_cases = [
        # (valid_tokens, active_resident_count, permute_slots)
        (8, 0, False),   # 0% hit rate (all CPU)
        (8, cap, False), # ~50% hit rate
        (5, cap, True),  # partial valid_tokens=5, permuted slot_table!
        (1, cap, True),  # valid_tokens=1, 100% hits on resident slots
        (0, cap, False), # valid_tokens=0 (all padded!)
        (8, cap // 2, True),  # half cache capacity active
    ]
    for step_idx, (vt, active_res, permute_slots) in enumerate(replay_cases):
        x_cpu = torch.randn((m_cap, h), dtype=torch.bfloat16, generator=rng)
        w_cpu = torch.rand((m_cap, k), dtype=torch.float32, generator=rng)
        if step_idx == 3:
            # Force 100% hit on slot 0..active_res-1
            ids_cpu = torch.randint(0, active_res, (m_cap, k), dtype=torch.int32, generator=rng)
        else:
            ids_cpu = torch.randint(0, e_cnt, (m_cap, k), dtype=torch.int32, generator=rng)

        # Build live slot_table AND update packed NPU cache weights in-place when permuting!
        slot_cpu = torch.full((e_cnt,), -1, dtype=torch.int32)
        if permute_slots and active_res > 0:
            # Pick a shifted set of resident experts and update cache tensors in-place!
            chosen = [(step_idx + s) % e_cnt for s in range(active_res)]
            new_w13, new_w2 = pack_cache_slots(cpu_engine, chosen, device="cpu")
            for dst, src in zip(w13, new_w13):
                dst[:active_res].copy_(src)
            for dst, src in zip(w2, new_w2):
                dst[:active_res].copy_(src)
            for s, eid in enumerate(chosen):
                slot_cpu[eid] = s
        elif active_res > 0:
            # Restore original 0..cap-1 into slots
            new_w13, new_w2 = pack_cache_slots(cpu_engine, resident_experts, device="cpu")
            for dst, src in zip(w13, new_w13):
                dst.copy_(src)
            for dst, src in zip(w2, new_w2):
                dst.copy_(src)
            for s in range(active_res):
                slot_cpu[resident_experts[s]] = s

        gb["x"].copy_(x_cpu)
        gb["topk_ids"].copy_(ids_cpu)
        gb["topk_weights"].copy_(w_cpu)
        gb["slot_table"].copy_(slot_cpu)
        gb["valid_tokens"].fill_(vt)
        torch.npu.synchronize()

        graph.replay()
        torch.npu.synchronize()

        # Independent reference
        ref_ids = ids_cpu.clone()
        if vt < m_cap:
            ref_ids[vt:, :] = -1
        ref_cpu = cpu_engine.forward(x_cpu, ref_ids, w_cpu).bfloat16().float()
        actual = gb["final_out"].cpu().float()
        assert torch.isfinite(actual).all(), (name, step_idx)
        if vt > 0:
            rel = float((actual[:vt] - ref_cpu[:vt]).norm() / ref_cpu[:vt].norm().clamp_min(1e-20))
            assert rel < 1e-3, f"{name} Graph replay {step_idx} vt={vt}: rel_l2={rel}"
        if vt < m_cap:
            assert actual[vt:].count_nonzero() == 0, f"{name} Graph replay {step_idx}: padded rows nonzero!"

        _, _, _, _, hdelta = reference_route_split(ids_cpu, slot_cpu, vt, cap)
        expected_hist += hdelta
        assert torch.equal(gb["histogram"].cpu(), expected_hist), (name, step_idx, gb["histogram"].cpu()[-4:], expected_hist[-4:])
    del cb_mgr
    print(f"PASS {name} ({h},{i}) captured NPU Graph with 6 live slot_table/valid_tokens replays + exact histogram", flush=True)


def run_benchmarks(ops, include_hybrid=True):
    from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import load_library as load_dsv41

    dsv41 = load_dsv41()
    ops.precompile_g32_cache()
    print("\n=== Microbenchmarks on Ascend 910B3 (NPU 1) ===", flush=True)

    # 1. Standalone operator latency (µs) via NPU Events inside a captured NPU Graph batch
    def bench_op(label, fn, iters=200, warmup=20):
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            for _ in range(warmup):
                fn()
        stream.synchronize()
        # Time 10 back-to-back calls per sample via NPU events to avoid host overhead
        batch = 10
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            for _ in range(batch):
                fn()
        stream.synchronize()
        with torch.npu.stream(stream):
            for _ in range(5):
                graph.replay()
        stream.synchronize()
        samples = []
        for _ in range(50):
            s = torch.npu.Event(enable_timing=True)
            e = torch.npu.Event(enable_timing=True)
            with torch.npu.stream(stream):
                s.record(stream)
                graph.replay()
                e.record(stream)
            stream.synchronize()
            samples.append(s.elapsed_time(e) * 1000.0 / batch)  # us per op
        samples.sort()
        med = samples[len(samples) // 2]
        p95 = samples[int(len(samples) * 0.95)]
        print(f"  {label:56s}: median={med:7.2f} us  p95={p95:7.2f} us", flush=True)

    rng = torch.Generator().manual_seed(999)
    for model_name, e_cnt, cap, h, i, k in (
        ("Qwen4-35B-A3B", 256, 128, 2048, 512, 8),
        ("DSV4.1-Flash", 384, 128, 5120, 2304, 6),
    ):
        print(f"\n--- Standalone g32_cache ops ({model_name}: H={h}, E={e_cnt}, cap={cap}, K={k}, 50% hit) ---", flush=True)
        for m in (1, 4, 6, 8):
            slots = m * k
            topk = torch.empty((m, k), dtype=torch.int32)
            for tok in range(m):
                for j in range(k):
                    topk[tok, j] = (tok * k + j) % cap if j < k // 2 else cap + ((tok * k + j) % (e_cnt - cap))
            topk_d = topk.npu()
            slot_d = torch.full((e_cnt,), -1, dtype=torch.int32, device="npu")
            slot_d[:cap] = torch.arange(cap, dtype=torch.int32, device="npu")
            vt_d = torch.tensor([m], dtype=torch.int32, device="npu")
            hit_meta = torch.zeros(4 * (cap + 1), dtype=torch.int32, device="npu")
            hit_order = torch.zeros(slots, dtype=torch.int32, device="npu")
            hit_route_idx = torch.zeros(slots, dtype=torch.int32, device="npu")
            miss_ids = torch.full((m, k), -1, dtype=torch.int32, device="npu")
            hist = torch.zeros(e_cnt + 2, dtype=torch.int64, device="npu")
            qx = torch.randint(-127, 128, (m, h), dtype=torch.int8, generator=rng).npu()
            sx = torch.rand(m, dtype=torch.float32, generator=rng).npu()
            out_qx = torch.empty((slots, h), dtype=torch.int8, device="npu")
            out_sx = torch.empty((slots,), dtype=torch.float32, device="npu")
            hit_y_bf16 = torch.randn((slots, h), dtype=torch.bfloat16, generator=rng).npu()
            hit_y_fp16 = torch.randn((slots, h), dtype=torch.float16, generator=rng).npu()
            hit_y_fp32 = torch.randn((slots, h), dtype=torch.float32, generator=rng).npu()
            weights = torch.rand((m, k), dtype=torch.float32, generator=rng).npu()
            out_hit_bf16 = torch.empty((m, h), dtype=torch.bfloat16, device="npu")
            out_hit_fp32 = torch.empty((m, h), dtype=torch.float32, device="npu")

            # Populate hit_meta/order once before benchmarking gather/combine
            ops.g32_cache_route_split(topk_d, slot_d, vt_d, hit_meta, hit_order, hit_route_idx, miss_ids, hist, cap, True)
            torch.npu.synchronize()

            bench_op(f"route_split        M={m} (track=True)", lambda: ops.g32_cache_route_split(
                topk_d, slot_d, vt_d, hit_meta, hit_order, hit_route_idx, miss_ids, hist, cap, True))
            bench_op(f"gather_qint8       M={m} (H={h})", lambda: ops.g32_cache_gather_qint8(
                qx, sx, hit_order, hit_meta, out_qx, out_sx))
            bench_op(f"combine_bf16->bf16 M={m} (H={h})", lambda: ops.g32_cache_weighted_combine(
                hit_y_bf16, weights, hit_order, hit_route_idx, hit_meta, out_hit_bf16))
            bench_op(f"combine_bf16->fp32 M={m} (H={h})", lambda: ops.g32_cache_weighted_combine(
                hit_y_bf16, weights, hit_order, hit_route_idx, hit_meta, out_hit_fp32))
            bench_op(f"combine_fp16->bf16 M={m} (H={h})", lambda: ops.g32_cache_weighted_combine(
                hit_y_fp16, weights, hit_order, hit_route_idx, hit_meta, out_hit_bf16))
            bench_op(f"combine_fp16->fp32 M={m} (H={h})", lambda: ops.g32_cache_weighted_combine(
                hit_y_fp16, weights, hit_order, hit_route_idx, hit_meta, out_hit_fp32))
            bench_op(f"combine_fp32->bf16 M={m} (H={h})", lambda: ops.g32_cache_weighted_combine(
                hit_y_fp32, weights, hit_order, hit_route_idx, hit_meta, out_hit_bf16))

    if not include_hybrid:
        return

    # 2. Full Hybrid Layer Benchmark (4 NUMA x 20 threads = 80 CPU workers):
    #    Async overlap vs Serial vs 100% CPU vs 100% NPU (in-Graph)
    for model_name, e_cnt, cap, h, i, k, limit in (
        ("Qwen4-35B-A3B", 32, 16, 2048, 512, 8, float("inf")),
        ("DSV4.1-Flash", 24, 12, 5120, 2304, 6, 10.0),
    ):
        print(f"\n--- Full Hybrid Layer ({model_name}: H={h}, I={i}, K={k}, 80 CPU threads) ---", flush=True)
        swiglu_limit = float(limit) if (math.isfinite(limit) and limit > 0.0) else 3.4e38
        fixtures = make_g32_fixtures(h, i, e_cnt, seed=700 + i)
        cpu_engine = torch.classes.nanovllm.QuaRotG32MoE(e_cnt, h, i, 4, [], 20, limit, True, True)
        for e, parts in enumerate(fixtures):
            cpu_engine.load_expert(e, *parts)
        w13, w2 = pack_cache_slots(cpu_engine, list(range(cap)))
        dsv41.precompile_h32_quant(h, True, False)
        dsv41.precompile_grouped_gemm("int4_g32", h, 2 * i); dsv41.precompile_swiglu_h32_quant(i, True)
        dsv41.precompile_grouped_gemm("int4_g32", i, h)
        scratch1 = torch.empty(dsv41.int4_g32_a8_scratch(h, 2 * i, 0), dtype=torch.uint8, device="npu")
        scratch2 = torch.empty(dsv41.int4_g32_a8_scratch(i, h, 0), dtype=torch.uint8, device="npu")

        stream = torch.npu.Stream()
        cb_mgr = torch.classes.nanovllm.NpuCallbackManager(int(stream.npu_stream), 0)

        for m in (1, 4, 6, 8):
            slots = m * k
            x_d = torch.randn((m, h), dtype=torch.bfloat16, generator=rng).npu()
            w_d = torch.rand((m, k), dtype=torch.float32, generator=rng).npu()
            vt_d = torch.tensor([m], dtype=torch.int32, device="npu")
            slot_d = torch.full((e_cnt,), -1, dtype=torch.int32, device="npu")
            slot_d[:cap] = torch.arange(cap, dtype=torch.int32, device="npu")
            hit_meta = torch.zeros(4 * (cap + 1), dtype=torch.int32, device="npu")
            hit_order = torch.zeros(slots, dtype=torch.int32, device="npu")
            hit_route_idx = torch.zeros(slots, dtype=torch.int32, device="npu")
            miss_ids = torch.full((m, k), -1, dtype=torch.int32, device="npu")
            hist = torch.zeros(e_cnt + 2, dtype=torch.int64, device="npu")
            qx = torch.empty((m, h), dtype=torch.int8, device="npu")
            sx = torch.empty((m,), dtype=torch.float32, device="npu")
            hit_qx = torch.empty((slots, h), dtype=torch.int8, device="npu")
            hit_sx = torch.empty((slots,), dtype=torch.float32, device="npu")
            hit_gu = torch.empty((slots, 2 * i), dtype=torch.bfloat16, device="npu")
            hit_qmid = torch.empty((slots, i), dtype=torch.int8, device="npu")
            hit_smid = torch.empty((slots,), dtype=torch.float32, device="npu")
            hit_y = torch.empty((slots, h), dtype=torch.bfloat16, device="npu")
            out_hit = torch.empty((m, h), dtype=torch.float32, device="npu")
            cpu_out = torch.empty((m, h), dtype=torch.float32, device="npu")
            final_out = torch.empty((m, h), dtype=torch.bfloat16, device="npu")
            cpu_ctx = torch.classes.nanovllm.MXFP4MoEContext(cpu_engine, m, k, 1)

            def make_ids(hit_frac):
                nh = int(round(k * hit_frac))
                ids = torch.empty((m, k), dtype=torch.int32)
                for tok in range(m):
                    for j in range(k):
                        if j < nh:
                            ids[tok, j] = (tok * k + j) % cap
                        else:
                            ids[tok, j] = cap + ((tok * k + j) % (e_cnt - cap))
                return ids.npu()

            def npu_hit_branch():
                dsv41.h32_quant(x_d, qx, sx, False, None)
                ops.g32_cache_gather_qint8(qx, sx, hit_order, hit_meta, hit_qx, hit_sx)
                dsv41.int4_g32_a8(hit_qx, w13[0], w13[1], w13[2], hit_sx, hit_meta, hit_gu, scratch1, False)
                dsv41.swiglu_h32_quant(hit_gu, hit_qmid, hit_smid, swiglu_limit, hit_meta[1:2])
                dsv41.int4_g32_a8(hit_qmid, w2[0], w2[1], w2[2], hit_smid, hit_meta, hit_y, scratch2, False)
                ops.g32_cache_weighted_combine(hit_y, w_d, hit_order, hit_route_idx, hit_meta, out_hit)

            def measure_graph(fn, topk_tensor, iters=40, warmup=5):
                topk_buf = topk_tensor.clone()
                with torch.npu.stream(stream):
                    for _ in range(warmup):
                        fn(topk_buf)
                stream.synchronize()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g, stream=stream):
                    fn(topk_buf)
                stream.synchronize()
                # Warmup graph replays on the captured stream
                with torch.npu.stream(stream):
                    for _ in range(5):
                        g.replay()
                torch.npu.synchronize()
                times = []
                for _ in range(iters):
                    t0 = time.perf_counter()
                    with torch.npu.stream(stream):
                        g.replay()
                    torch.npu.synchronize()
                    times.append((time.perf_counter() - t0) * 1e6)
                times.sort()
                return times[len(times) // 2]

            def async_fn(ids_buf):
                ops.g32_cache_route_split(ids_buf, slot_d, vt_d, hit_meta, hit_order, hit_route_idx, miss_ids, hist, cap, True)
                torch.ops.nanovllm.mxfp4_moe_npu_start(x_d, miss_ids, w_d, cpu_ctx)
                npu_hit_branch()
                torch.ops.nanovllm.mxfp4_moe_npu_wait_out(cpu_out, cpu_ctx)
                final_out.copy_((out_hit + cpu_out).to(torch.bfloat16))

            def serial_fn(ids_buf):
                ops.g32_cache_route_split(ids_buf, slot_d, vt_d, hit_meta, hit_order, hit_route_idx, miss_ids, hist, cap, True)
                npu_hit_branch()
                torch.ops.nanovllm.mxfp4_moe_npu_out(x_d, miss_ids, w_d, cpu_ctx, cpu_out)
                final_out.copy_((out_hit + cpu_out).to(torch.bfloat16))

            def cpu_only_fn(ids_buf):
                torch.ops.nanovllm.mxfp4_moe_npu_out(x_d, ids_buf, w_d, cpu_ctx, cpu_out)
                final_out.copy_(cpu_out.to(torch.bfloat16))

            ids_0 = make_ids(0.0)
            ids_50 = make_ids(0.5)
            ids_75 = make_ids(0.75)
            ids_100 = make_ids(1.0)
            t_cpu = measure_graph(cpu_only_fn, ids_0)
            t_ser50 = measure_graph(serial_fn, ids_50)
            t_ovl50 = measure_graph(async_fn, ids_50)
            t_ovl75 = measure_graph(async_fn, ids_75)
            t_npu100 = measure_graph(async_fn, ids_100)
            print(
                f"  M={m:2d}: 100%CPU={t_cpu:7.1f}us | 50%Serial={t_ser50:7.1f}us | 50%Overlap={t_ovl50:7.1f}us ({t_cpu/t_ovl50:.2f}x) | 75%Overlap={t_ovl75:7.1f}us ({t_cpu/t_ovl75:.2f}x) | 100%NPU={t_npu100:7.1f}us",
                flush=True,
            )
        del cb_mgr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-lib", required=True, type=Path)
    parser.add_argument("--native-dir", required=True, type=Path)
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--standalone-bench", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.npu.set_device(0)
    torch.ops.load_library(str(args.cpu_lib.resolve()))
    from moe_ascend_npu.offload.native import load_library as load_offload

    ops = load_offload(str(args.native_dir.resolve()))
    ops.precompile_g32_cache()
    ops.precompile_g32_cache(-1, True, True)
    ops.precompile_g32_cache(-1, True, True, True)
    ops.precompile_g32_cache(-1, True, True, False)
    print("PASS precompile_g32_cache() (default + 3-arg compat + include_fp16_in=True/False)", flush=True)

    test_route_split_unit(ops)
    test_gather_and_combine_unit(ops)
    test_route_split_dsv41_gather_fp16_combine(ops)
    test_hybrid_e2e_and_graph(ops, "Qwen4-35B-A3B-H128", 32, 16, 2048, 512, 8, float("inf"), mid_hadamard=128)
    test_hybrid_e2e_and_graph(ops, "DSV4.1-Flash-H32", 24, 12, 5120, 2304, 6, 10.0, mid_hadamard=32)
    if args.bench or args.standalone_bench:
        run_benchmarks(ops, include_hybrid=args.bench)
    print("\nALL g32_cache KERNEL TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
