"""BF16 window attention: causal C0 and full-block, noncausal DSpark draft.

Both entries share sink softmax and output normalization. The causal entry
reads paged KV; the draft entry consumes the explicitly gathered dense window.
"""

from __future__ import annotations

from ascendflow import jit
from ascendflow import language as N

from deepseek_v4_1_kernels.ascendflow_ops.attention_gather import (
    copy_window_pages,
    query_metadata,
)
from deepseek_v4_1_kernels.ascendflow_ops.sparse_attention import pv_tile, qk_tiles

NEG_INF = float("-inf")
# ruff: noqa: F821


@N.inline
def window_softmax(
    scores, probabilities, sinks, sums, buffers, sid, head, visible, S, SCALE, BM, VR
):
    score, prob, bias, sink, maximum, denom, partial, broadcast = buffers
    N.fill(bias, 0.0)
    N.fill(bias, NEG_INF, mask=N.arange(S) >= visible)
    for block in N.serial(BM // 2 // VR):
        local = block * VR
        row = sid * (BM // 2) + local
        N.copy(scores[row : row + VR, :], score)
        N.copy(sinks[head + row : head + row + VR], sink)
        N.mul(score, SCALE, out=score)
        N.add(score, bias[None, :], out=score)
        N.reduce_max(
            score,
            axis=1,
            out=maximum,
            scratch=partial,
            order="block8_then_packed_merge",
        )
        N.maximum(maximum, sink, out=maximum)
        N.sub(sink, maximum, out=sink)
        N.exp(sink, out=sink)
        N.sub(score, maximum[:, None], out=score, scratch=broadcast)
        N.exp(score, out=score)
        N.cast(score, out=prob)
        N.reduce_sum(
            score, axis=1, out=denom, scratch=partial, order="block8_then_packed_merge"
        )
        N.add(denom, sink, out=denom)
        N.copy(denom, sums[local : local + VR])
        N.copy(prob, probabilities[row : row + VR, :])


@N.inline
def window_finish(products, sums, destination, buffers, sid, REFINE, BM):
    pv, output, inverse, refine, ones, broadcast = buffers
    for block in N.serial(BM // 2 // 8):
        local = block * 8
        row = sid * (BM // 2) + local
        N.copy(products[row : row + 8, :], pv)
        N.div(ones, sums[local : local + 8], out=inverse)
        if REFINE:
            N.mul(inverse, sums[local : local + 8], out=refine)
            N.mul(refine, -1.0, out=refine)
            N.add(refine, 2.0, out=refine)
            N.mul(inverse, refine, out=inverse)
        N.mul(pv, inverse[:, None], out=pv, scratch=broadcast)
        N.cast(pv, out=output)
        N.copy(output, destination[row : row + 8, :])


@jit(disjoint_external=True)
def swa_mla(
    q: N.Tensor((T, H, D), N.bf16),
    kv: N.Tensor((BLOCKS, 128, 1, D), N.bf16),
    block_table: N.Tensor((B, TABLE_PAGES), N.i32),
    cu_seqlens_q: N.Tensor((CU,), N.i32),
    seqused_kv: N.Tensor((B,), N.i32),
    window_lengths: N.Tensor((T, 1), N.i32),
    sinks: N.Tensor((H,), N.f32),
    attention_out: N.Tensor((T, H, D), N.bf16, access="write", write_disjoint=True),
    BLOCKS: N.i64,
    TABLE_PAGES: N.i64,
    CU: N.i64(minimum=2),
    B: N.i64(minimum=1),
    T: N.i64(minimum=1),
    H: N.constexpr = 64,
    D: N.constexpr = 512,
    BM: N.constexpr = 64,
    VR: N.constexpr = 16,
    GROUPS: N.constexpr = 20,
    SCALE: N.constexpr = 0.04419417382415922,
):
    with N.Kernel(GROUPS, kind="mixed") as group:
        assert H % BM == 0 and (BM == 16 or BM == 32 or BM == 64), "complete head tiles"
        assert (VR == 8 or VR == 16) and (BM // 2) % VR == 0, "vector head tiles"
        assert D % 256 == 0 and SCALE > 0.0, "window geometry"
        WORKERS = GROUPS
        Score = N.alloc_workspace((WORKERS, 2, BM, 128), N.f32, name="Score")
        P = N.alloc_workspace((WORKERS, 2, BM, 128), N.bf16, name="P")
        PV = N.alloc_workspace((WORKERS, 2, BM, D), N.f32, name="PV")
        scores = N.slotted_view(Score[group, :, :, :])
        probabilities = N.slotted_view(P[group, :, :, :])
        products = N.slotted_view(PV[group, :, :, :])
        q1 = N.alloc_l1((BM, D), N.bf16)
        kv1 = N.alloc_l1((128, 256), N.bf16, slots=2)
        resident = N.alloc_l1((128, D), N.bf16, slots=1)
        p1 = N.alloc_l1((BM, 128), N.bf16, slots=2)
        a0 = N.alloc_l0a((BM, 128), N.bf16, slots=N.max(2, D // 128))
        b0 = N.alloc_l0b((128, 128), N.bf16, slots=2)
        c0 = N.alloc_l0c((BM, 256), N.f32)
        score = N.alloc_ub((VR, 128), N.f32)
        prob = N.alloc_ub((VR, 128), N.bf16)
        bias = N.alloc_ub((128,), N.f32)
        sink = N.alloc_ub((VR,), N.f32)
        maximum = N.alloc_ub((VR,), N.f32)
        denom = N.alloc_ub((VR,), N.f32)
        final_l = N.alloc_ub((BM // 2,), N.f32, slots=2)
        partial = N.alloc_ub((VR * 16,), N.f32)
        broadcast = N.alloc_ub((VR, 8), N.f32)
        pv = N.alloc_ub((8, D), N.f32)
        output = N.alloc_ub((8, D), N.bf16)
        inverse = N.alloc_ub((8,), N.f32)
        ones = N.alloc_ub((8,), N.f32)
        update_broadcast = N.alloc_ub((8, 8), N.f32)
        with N.Cube():
            N.fill(resident.slot(0), 0.0)
            for bank in N.unroll(2):
                N.fill(kv1.slot(bank), 0.0)
        with N.Vector():
            N.fill(ones, 1.0)
        l1 = (q1, kv1, resident)
        l0 = (a0, b0, c0)
        for task in N.Dataflow(
            N.ceildiv(N.max(0, T * (H // BM) - group), WORKERS),
            issue_order={"cube": ("pv", "qk"), "vector": ("softmax", "finish")},
        ):
            owner = group + task * WORKERS
            token = owner // (H // BM)
            head = (owner % (H // BM)) * BM
            # The third cache element is dead for S=128/KEEP=1; it is never
            # referenced by either helper's surviving constexpr branches.
            cache = (kv, block_table, kv[0, :, 0, :])
            with N.Cube(), N.Stage(0, name="qk"):
                batch, count, offset, right, visible = query_metadata(
                    cu_seqlens_q, seqused_kv, window_lengths, token, B, 128
                )
                N.copy(q[token, head : head + BM, :], q1)
                qk_tiles(
                    cache,
                    (batch, right, visible),
                    scores.at(task),
                    l1,
                    l0,
                    S=128,
                    PAGE=128,
                    D=D,
                    C=128,
                    TABLE_PAGES=TABLE_PAGES,
                    KEEP=1,
                    CACHE_Q=True,
                    WINDOW_RING=False,
                    WINDOW_ROWS=visible,
                )
            with N.Vector() as sid, N.Stage(1, name="softmax"):
                batch, count, offset, right, visible = query_metadata(
                    cu_seqlens_q, seqused_kv, window_lengths, token, B, 128
                )
                window_softmax(
                    scores.at(task),
                    probabilities.at(task),
                    sinks,
                    final_l.at(task),
                    (score, prob, bias, sink, maximum, denom, partial, broadcast),
                    sid,
                    head,
                    visible,
                    128,
                    SCALE,
                    BM,
                    VR,
                )
            with N.Cube(), N.Stage(1, name="pv"):
                pv_tile(
                    cache,
                    (0, 0, 0),
                    probabilities.at(task),
                    products.at(task),
                    l1,
                    p1,
                    l0,
                    S=128,
                    PAGE=128,
                    D=D,
                    C=128,
                    TABLE_PAGES=TABLE_PAGES,
                    KEEP=1,
                )
            with N.Vector() as sid, N.Stage(2, name="finish"):
                # The refine handle is unused in the causal specialization.
                window_finish(
                    products.at(task),
                    final_l.at(task),
                    attention_out[token, head : head + BM, :],
                    (pv, output, inverse, inverse, ones, update_broadcast),
                    sid,
                    False,
                    BM,
                )


@N.inline
def draft_metadata(cu, lengths, token, B, COLUMNS, S):
    batch = 0
    span = B
    for step in N.serial(32):
        if span > 1:
            half = span // 2
            candidate = N.min(B - 1, batch + half)
            start = N.load_index(cu[candidate : candidate + 1])
            if start <= token:
                batch = candidate
            span = span - half
    begin = N.load_index(cu[batch : batch + 1])
    end = N.load_index(cu[batch + 1 : batch + 2])
    length = N.load_index(lengths[batch : batch + 1])
    count = end - begin
    first = N.max(0, length - count - 128)
    visible = N.max(0, length - first)
    if token < begin or token >= end or length < count or visible > S or length > COLUMNS * 128:
        visible = 0
    return batch, first, visible


@N.inline
def draft_qk(q1, kv, table, score, a1, a0, b0, c0, batch, first, visible, COLUMNS, S, D):
    for part in N.unroll(D // 128):
        N.copy(q1[:, part * 128 : (part + 1) * 128], a0.slot(part))
    for tile in N.serial(S // 128):
        for panel in N.Pipelined(D // 256, issue_order=("load", "operand", "dot")):
            d = panel * 256
            with N.Stage(0, name="load"):
                rows = N.min(128, N.max(0, visible - tile * 128))
                copy_window_pages(
                    kv, table, a1.at(panel), batch=batch,
                    length=first + tile * 128 + rows, visible=rows, feature=d,
                    PAGE=128, C=256, TABLE_PAGES=COLUMNS,
                )
            with N.Stage(1, name="operand"):
                for part in N.unroll(2):
                    N.copy(
                        a1.at(panel)[:, part * 128 : (part + 1) * 128],
                        b0.slot(part),
                        transpose=True,
                    )
            with N.Stage(2, name="dot"):
                for part in N.unroll(2):
                    N.matmul(
                        a0.slot(panel * 2 + part),
                        b0.slot(part),
                        accum=c0[:, :128],
                        initialize=panel == 0 if part == 0 else False,
                    )
        N.copy(c0[:, :128], score[:, tile * 128 : (tile + 1) * 128])


@N.inline
def draft_pv(kv, table, p, products, p1, v1, a0, b0, c0, batch, first, visible, COLUMNS, S, D):
    for column in N.serial(D // 256):
        d = column * 256
        for tile in N.Pipelined(S // 128, issue_order=("load", "operand", "dot")):
            with N.Stage(0, name="load"):
                pp = N.copy(p[:, tile * 128 : (tile + 1) * 128], p1.at(tile))
                rows = N.min(128, N.max(0, visible - tile * 128))
                copy_window_pages(
                    kv, table, v1.at(tile), batch=batch,
                    length=first + tile * 128 + rows, visible=rows, feature=d,
                    PAGE=128, C=256, TABLE_PAGES=COLUMNS,
                )
            with N.Stage(1, name="operand"):
                N.copy(pp, a0.at(tile))
                for part in N.unroll(2):
                    N.copy(v1.at(tile)[:, part * 128 : (part + 1) * 128], b0.slot(part))
            with N.Stage(2, name="dot"):
                for part in N.unroll(2):
                    N.matmul(
                        a0.at(tile),
                        b0.slot(part),
                        accum=c0[:, part * 128 : (part + 1) * 128],
                        initialize=tile == 0,
                    )
        N.copy(c0, products[:, d : d + 256])


@jit(disjoint_external=True)
def draft_swa(
    q: N.Tensor((T, H, 512), N.bf16),
    kv: N.Tensor((PAGES, 128, 1, 512), N.bf16),
    table: N.Tensor((B, COLUMNS), N.i32),
    cu: N.Tensor((CU,), N.i32),
    lengths: N.Tensor((B,), N.i32),
    sinks: N.Tensor((H,), N.f32),
    out: N.Tensor((T, H, 512), N.bf16, access="write", write_disjoint=True),
    PAGES: N.i64(minimum=1),
    COLUMNS: N.i64(minimum=1),
    CU: N.i64(minimum=2),
    B: N.i64(minimum=1),
    T: N.i64(minimum=1),
    H: N.constexpr = 64,
    S: N.constexpr = 256,
    GROUPS: N.constexpr = 20,
):
    with N.Kernel(GROUPS, kind="mixed") as group:
        assert S > 0 and S % 128 == 0, (
            "complete DSpark window panels"
        )
        assert H == 32 or H == 64, "draft attention local heads"
        WORKERS = GROUPS
        Score = N.alloc_workspace((WORKERS, 2, H, S), N.f32, name="Score")
        P = N.alloc_workspace((WORKERS, 2, H, S), N.bf16, name="P")
        PV = N.alloc_workspace((WORKERS, 2, H, 512), N.f32, name="PV")
        scores = N.slotted_view(Score[group, :, :, :])
        probabilities = N.slotted_view(P[group, :, :, :])
        products = N.slotted_view(PV[group, :, :, :])
        q1 = N.alloc_l1((H, 512), N.bf16)
        kv1 = N.alloc_l1((128, 256), N.bf16, slots=2)
        p1 = N.alloc_l1((H, 128), N.bf16, slots=2)
        a0 = N.alloc_l0a((H, 128), N.bf16, slots=4)
        b0 = N.alloc_l0b((128, 128), N.bf16, slots=2)
        c0 = N.alloc_l0c((H, 256), N.f32)
        score = N.alloc_ub((16, S), N.f32)
        prob = N.alloc_ub((16, S), N.bf16)
        bias = N.alloc_ub((S,), N.f32)
        sink = N.alloc_ub((16,), N.f32)
        maximum = N.alloc_ub((16,), N.f32)
        denom = N.alloc_ub((16,), N.f32)
        final_l = N.alloc_ub((H // 2,), N.f32, slots=2)
        partial = N.alloc_ub((16 * (S // 8 + (S // 64 if S > 512 else 0)),), N.f32)
        broadcast = N.alloc_ub((16, 8), N.f32)
        pv = N.alloc_ub((8, 512), N.f32)
        output = N.alloc_ub((8, 512), N.bf16)
        inverse = N.alloc_ub((8,), N.f32)
        refine = N.alloc_ub((8,), N.f32)
        ones = N.alloc_ub((8,), N.f32)
        update_broadcast = N.alloc_ub((8, 8), N.f32)
        with N.Cube():
            for bank in N.unroll(2):
                N.fill(kv1.slot(bank), 0.0)
        with N.Vector():
            N.fill(ones, 1.0)
        for task in N.Dataflow(
            N.ceildiv(N.max(0, T - group), WORKERS),
            issue_order={"cube": ("pv", "qk"), "vector": ("softmax", "finish")},
        ):
            token = group + task * WORKERS
            with N.Cube(), N.Stage(0, name="qk"):
                batch, first, visible = draft_metadata(cu, lengths, token, B, COLUMNS, S)
                N.copy(q[token, :, :], q1)
                draft_qk(q1, kv, table, scores.at(task), kv1, a0, b0, c0,
                         batch, first, visible, COLUMNS, S, 512)
            with N.Vector() as sid, N.Stage(1, name="softmax"):
                batch, first, visible = draft_metadata(cu, lengths, token, B, COLUMNS, S)
                window_softmax(
                    scores.at(task),
                    probabilities.at(task),
                    sinks,
                    final_l.at(task),
                    (score, prob, bias, sink, maximum, denom, partial, broadcast),
                    sid,
                    0,
                    visible,
                    S,
                    0.04419417382415922,
                    H,
                    16,
                )
            with N.Cube(), N.Stage(1, name="pv"):
                batch, first, visible = draft_metadata(cu, lengths, token, B, COLUMNS, S)
                draft_pv(
                    kv,
                    table,
                    probabilities.at(task),
                    products.at(task),
                    p1,
                    kv1,
                    a0,
                    b0,
                    c0,
                    batch,
                    first,
                    visible,
                    COLUMNS,
                    S,
                    512,
                )
            with N.Vector() as sid, N.Stage(2, name="finish"):
                window_finish(
                    products.at(task),
                    final_l.at(task),
                    out[token, :, :],
                    (pv, output, inverse, refine, ones, update_broadcast),
                    sid,
                    True,
                    H,
                )
