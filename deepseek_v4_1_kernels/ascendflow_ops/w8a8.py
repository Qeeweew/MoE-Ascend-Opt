"""Group-128/256 W8A8 for 910B: explicit INT8 Cube and FP32 Vector reduction.

The weight matrix is logical [N,K] (ND or native C0=32 NZ). Both scale
matrices are group-major: A_scale[K/GROUP_SIZE,M], W_scale[K/GROUP_SIZE,N], all FP16.
Only a bounded FP16 partial ring crosses Cube/Vector; no matrix GM padding.
"""

from __future__ import annotations

from ascendflow import jit
from ascendflow import language as T

# ruff: noqa: E712, F821


@T.inline
def _quantize_group(
    A,
    Q,
    S,
    M,
    K,
    ROWS,
    GROUPS,
    GROUP_SIZE,
    ACTIVATION_SCALE_MULTIPLIER,
    group,
    BATCHES,
    BATCHED,
):
    assert K > 0 and K % GROUP_SIZE == 0, "positive M and group-aligned K required"
    assert GROUP_SIZE == 128 or GROUP_SIZE == 256, "group128/256 required"
    assert ROWS % 16 == 0 and ROWS * GROUP_SIZE <= 8192, (
        "rows need bounded complete Vector groups"
    )
    raw = T.alloc_ub((ROWS, GROUP_SIZE), T.bf16, slots=2)
    x = T.alloc_ub((ROWS, GROUP_SIZE), T.f32)
    temp = T.alloc_ub((ROWS, GROUP_SIZE), T.f32)
    normalized = T.alloc_ub((ROWS, GROUP_SIZE), T.f16)
    quant = T.alloc_ub((ROWS, GROUP_SIZE), T.i8, slots=2)
    integers = T.alloc_ub((ROWS, GROUP_SIZE), T.i32)
    partial = T.alloc_ub((ROWS * (GROUP_SIZE // 8),), T.f32)
    statistic = T.alloc_ub((ROWS,), T.f32)
    minimum = T.alloc_ub((ROWS,), T.f32)
    scale32 = T.alloc_ub((ROWS,), T.f32)
    scale16 = T.alloc_ub((ROWS,), T.f16, slots=2)
    broadcast = T.alloc_ub((ROWS, 8), T.f32)
    for slot in T.unroll(2):
        T.fill(raw.at(slot), 0)
    T.fill(minimum, 0.000000059604644775390625)
    SPAN = T.min(BATCHES, GROUPS)
    for wave in T.serial(T.ceildiv(BATCHES, GROUPS)):
        batch = wave * GROUPS + group % SPAN
        if batch < BATCHES:
            worker = group // SPAN
            workers = T.ceildiv(GROUPS - group % SPAN, SPAN)
            source = A[:, batch, :] if BATCHED else A
            target = Q[batch, :, :] if BATCHED else Q
            scales = S[batch, :, :] if BATCHED else S
            for tile in T.Pipelined(
                T.ceildiv(
                    T.max(T.ceildiv(M, ROWS) * (K // GROUP_SIZE) - worker, 0), workers
                ),
                issue_order=("store", "load", "compute"),
            ):
                index = worker + tile * workers
                row = (index // (K // GROUP_SIZE)) * ROWS
                mvalid = T.min(ROWS, M - row)
                kg = index % (K // GROUP_SIZE)
                with T.Stage(0, name="load"):
                    if mvalid != ROWS:
                        T.fill(raw.at(tile), 0)
                    T.copy(
                        source[
                            row : row + ROWS, kg * GROUP_SIZE : (kg + 1) * GROUP_SIZE
                        ],
                        raw.at(tile),
                        valid_rows=mvalid,
                    )
                with T.Stage(1, name="compute"):
                    xv = T.cast(raw.at(tile), out=x)
                    negative = T.mul(xv, -1.0, out=temp)
                    absolute = T.maximum(xv, negative, out=temp)
                    maxima = T.reduce_max(
                        absolute,
                        axis=1,
                        out=statistic,
                        scratch=partial,
                        order="block8_then_packed_merge",
                    )
                    initial = T.mul(maxima, 0.007874015748031496, out=scale32)
                    bounded = T.maximum(initial, minimum, out=scale32)
                    stored = T.cast(bounded, out=scale16.at(tile))
                    rounded = T.cast(stored, out=scale32)
                    divided = T.div(x, rounded[:, None], out=temp, scratch=broadcast)
                    rounded_int = T.cast(divided, out=integers)
                    rounded_float = T.cast(rounded_int, out=temp)
                    half = T.cast(rounded_float, out=normalized)
                    q = T.cast(half, out=quant.at(tile))
                    if ACTIVATION_SCALE_MULTIPLIER != 1.0:
                        stored = T.mul(
                            stored, ACTIVATION_SCALE_MULTIPLIER, out=scale16.at(tile)
                        )
                with T.Stage(2, name="store"):
                    T.copy(
                        q,
                        target[
                            row : row + ROWS, kg * GROUP_SIZE : (kg + 1) * GROUP_SIZE
                        ],
                        valid_rows=mvalid,
                    )
                    T.copy(stored, scales[kg, row : row + ROWS], valid=mvalid)


@jit(disjoint_external=True)
def quantize_bf16_group(
    A: T.Tensor((M, K), T.bf16),
    Q: T.Tensor((M, K), T.i8, access="write", write_disjoint=True),
    S: T.Tensor((K // GROUP_SIZE, M), T.f16, access="write", write_disjoint=True),
    M: T.i64(minimum=1),
    K: T.constexpr = 8192,
    ROWS: T.constexpr = 16,
    GROUPS: T.constexpr = 40,
    GROUP_SIZE: T.constexpr = 128,
    ACTIVATION_SCALE_MULTIPLIER: T.constexpr = 1.0,
):
    with T.Kernel(GROUPS, kind="vector") as group:
        _quantize_group(
            A,
            Q,
            S,
            M,
            K,
            ROWS,
            GROUPS,
            GROUP_SIZE,
            ACTIVATION_SCALE_MULTIPLIER,
            group,
            1,
            False,
        )


@jit(disjoint_external=True)
def quantize_bf16_batched(
    A: T.Tensor((M, BATCHES, K), T.bf16),
    Q: T.Tensor((BATCHES, M, K), T.i8, access="write", write_disjoint=True),
    S: T.Tensor(
        (BATCHES, K // GROUP_SIZE, M), T.f16, access="write", write_disjoint=True
    ),
    M: T.i64(minimum=1),
    BATCHES: T.constexpr = 8,
    K: T.constexpr = 4096,
    ROWS: T.constexpr = 16,
    GROUPS: T.constexpr = 40,
    GROUP_SIZE: T.constexpr = 256,
    ACTIVATION_SCALE_MULTIPLIER: T.constexpr = 128.0,
):
    with T.Kernel(GROUPS, kind="vector") as group:
        _quantize_group(
            A,
            Q,
            S,
            M,
            K,
            ROWS,
            GROUPS,
            GROUP_SIZE,
            ACTIVATION_SCALE_MULTIPLIER,
            group,
            BATCHES,
            True,
        )


@T.inline
def _gemm_blocked(
    A,
    W,
    AS,
    WS,
    C,
    group,
    M,
    N,
    K,
    GROUPS,
    GROUP_SIZE,
    ACTIVATION_SCALE_MULTIPLIER,
    BM,
    BN,
    OUT_DTYPE,
    PACK,
    PART_SLOTS,
    C0_SLOTS,
    B0_SLOTS,
    BRIDGE_SLOTS,
    BATCHES,
    BATCHED,
):
    """One panel pipeline, with exact row/group tails and batched views.

    Column tiles handle row tails; BM128 uses complete rows selected by policy.
    The two AIVs split columns for short rows and rows for BM128. This keeps
    the original small-M parallelism and the full-row DMA/bank phase of the
    larger tile without separate GEMM algorithms or a K-panel divisibility
    requirement. K tails only shorten the last panel's unrolled group loop.
    """
    assert GROUP_SIZE == 128 or GROUP_SIZE == 256, "group128/256 required"
    assert BRIDGE_SLOTS >= 2 and BRIDGE_SLOTS <= 4, "two to four bridge slots required"
    assert N % BN == 0 and K % GROUP_SIZE == 0, "tiled N and group-aligned K required"
    assert BM >= 16 and BM <= 128 and BM % 16 == 0, "BM16..128 required"
    assert BN == 128 or BN == 256, "BN128/256 required"
    assert PACK > 0 and PACK * GROUP_SIZE <= 2048, "bounded K panel required"
    ROW_SPLIT = BM == 128
    assert ROW_SPLIT == False or BN == 128, "BM128 uses full BN128 row DMA"
    VM = BM // 2 if ROW_SPLIT else BM
    VN = BN if ROW_SPLIT else BN // 2
    a1 = T.alloc_l1((BM, PACK * GROUP_SIZE), T.i8, slots=2)
    b1 = T.alloc_l1((BN, PACK * GROUP_SIZE), T.i8, slots=2)
    a0 = T.alloc_l0a((BM, GROUP_SIZE), T.i8, slots=2)
    b0 = T.alloc_l0b((GROUP_SIZE, BN), T.i8, slots=B0_SLOTS)
    c0 = T.alloc_l0c((BM, BN), T.i32, slots=C0_SLOTS)
    if ROW_SPLIT:
        row_bridge = T.alloc_workspace((GROUPS, BRIDGE_SLOTS, PACK, BM, BN), T.f16)
        row_part = T.alloc_ub((PACK, VM, BN), T.f16, slots=PART_SLOTS)
        a_scale = T.alloc_ub((PACK, VM), T.f16, slots=2)
        w_scale = T.alloc_ub((PACK, VN), T.f16, slots=2)
        row_sw = T.alloc_ub((2, BN), T.f16)
        row_coeff = T.alloc_ub((VM + 1, BN), T.f16)
        broadcast = T.alloc_ub((VM, 16), T.f16)
        row_total = T.alloc_ub((2, VM, 64), T.f32)
        row_output = T.alloc_ub((VM, 64), OUT_DTYPE)
    else:
        col_bridge = T.alloc_workspace((GROUPS, BRIDGE_SLOTS, PACK * BM, BN), T.f16)
        col_part = T.alloc_ub((PACK * VM, VN), T.f16, slots=PART_SLOTS)
        a_scale = T.alloc_ub((PACK, VM), T.f16, slots=2)
        w_scale = T.alloc_ub((PACK, VN), T.f16, slots=2)
        col_coeff = T.alloc_ub((VM, VN), T.f16)
        col_sw = T.alloc_ub((VN,), T.f16)
        col_total = T.alloc_ub((VM, VN), T.f32)
        col_output = T.alloc_ub((VM, VN), OUT_DTYPE)
        broadcast = T.alloc_ub((VM, 16), T.f16)
    SPAN = T.min(BATCHES, GROUPS)
    for wave in T.serial(T.ceildiv(BATCHES, GROUPS)):
        batch_id = wave * GROUPS + group % SPAN
        if batch_id < BATCHES:
            worker = group // SPAN
            workers = T.ceildiv(GROUPS - group % SPAN, SPAN)
            source_a = A[batch_id, :, :] if BATCHED else A
            source_w = W[batch_id * N : (batch_id + 1) * N, :] if BATCHED else W
            source_as = AS[batch_id, :, :] if BATCHED else AS
            source_ws = WS[:, batch_id * N : (batch_id + 1) * N] if BATCHED else WS
            destination = C[:, batch_id, :] if BATCHED else C
            for tile in T.serial(
                T.ceildiv(
                    T.max(
                        (M // BM if ROW_SPLIT else T.ceildiv(M, BM)) * (N // BN)
                        - worker,
                        0,
                    ),
                    workers,
                )
            ):
                index = worker + tile * workers
                row = index // (N // BN) * BM
                mvalid = BM if ROW_SPLIT else T.min(BM, M - row)
                col = index % (N // BN) * BN
                with T.Vector():
                    if ROW_SPLIT:
                        T.fill(row_total[0, :, :], 0)
                        T.fill(row_total[1, :, :], 0)
                    else:
                        T.fill(col_total, 0)
                        for slot in T.unroll(2):
                            T.fill(a_scale.at(slot), 0)
                for kgbase, panels, valid_groups in T.tile_ranges(
                    K // GROUP_SIZE, PACK
                ):
                    for panel in T.Dataflow(
                        panels,
                        issue_order={"vector": ("reduce", "partial")}
                        if ROW_SPLIT or PART_SLOTS == 1 or BM <= 32
                        else {},
                    ):
                        generation = kgbase // PACK + panel
                        kg = kgbase + panel * PACK
                        with T.Cube(), T.Stage(0, name="import"):
                            with T.CopyGroup(name="int8_panels"):
                                if ROW_SPLIT and valid_groups == PACK:
                                    av = T.copy(
                                        source_a[
                                            row : row + BM,
                                            kg * GROUP_SIZE : (kg + valid_groups)
                                            * GROUP_SIZE,
                                        ],
                                        a1.at(generation),
                                    )
                                else:
                                    av = T.copy(
                                        source_a[
                                            row : row + BM,
                                            kg * GROUP_SIZE : (kg + valid_groups)
                                            * GROUP_SIZE,
                                        ],
                                        a1.at(generation),
                                        pad_value=0,
                                        valid_rows=mvalid,
                                    )
                                wv = T.copy(
                                    source_w[
                                        col : col + BN,
                                        kg * GROUP_SIZE : (kg + valid_groups)
                                        * GROUP_SIZE,
                                    ],
                                    b1.at(generation),
                                    pad_value=0,
                                )
                        with T.Cube(), T.Stage(1, name="cube"):
                            for p in T.unroll(valid_groups):
                                aa = T.copy(
                                    av[:, p * GROUP_SIZE : (p + 1) * GROUP_SIZE],
                                    a0.at(p),
                                )
                                ww = T.copy(
                                    wv[:, p * GROUP_SIZE : (p + 1) * GROUP_SIZE],
                                    b0.at(p),
                                    transpose=True,
                                )
                                T.matmul(aa, ww, accum=c0.at(p), unit_flag=3)
                                if ROW_SPLIT:
                                    T.copy(
                                        c0.at(p),
                                        row_bridge[
                                            group, generation % BRIDGE_SLOTS, p, :, :
                                        ],
                                        dequant_scale=2.0 / GROUP_SIZE,
                                        unit_flag=3,
                                    )
                                else:
                                    T.copy(
                                        c0.at(p),
                                        col_bridge[
                                            group,
                                            generation % BRIDGE_SLOTS,
                                            p * BM : (p + 1) * BM,
                                            :,
                                        ],
                                        dequant_scale=2.0 / GROUP_SIZE,
                                        unit_flag=3,
                                    )
                        with T.Vector() as sid, T.Stage(2, name="partial"):
                            vector_row = row + sid * VM if ROW_SPLIT else row
                            vector_valid = VM if ROW_SPLIT else mvalid
                            vector_col = col if ROW_SPLIT else col + sid * VN
                            with T.CopyGroup(name="vector_batch"):
                                if ROW_SPLIT:
                                    T.copy(
                                        row_bridge[
                                            group,
                                            generation % BRIDGE_SLOTS,
                                            :valid_groups,
                                            sid * VM : (sid + 1) * VM,
                                            :,
                                        ],
                                        row_part.at(generation)[:valid_groups, :, :],
                                    )
                                else:
                                    T.copy(
                                        col_bridge[
                                            group,
                                            generation % BRIDGE_SLOTS,
                                            : valid_groups * BM,
                                            sid * VN : (sid + 1) * VN,
                                        ],
                                        col_part.at(generation)[
                                            : valid_groups * VM, :VN
                                        ],
                                    )
                                for p in T.unroll(valid_groups):
                                    if ROW_SPLIT:
                                        T.copy(
                                            source_as[
                                                kg + p, vector_row : vector_row + VM
                                            ],
                                            a_scale.at(generation)[p, :VM],
                                        )
                                    else:
                                        T.copy(
                                            source_as[
                                                kg + p, vector_row : vector_row + VM
                                            ],
                                            a_scale.at(generation)[p, :VM],
                                            valid=vector_valid,
                                        )
                                    if ROW_SPLIT == False:
                                        T.copy(
                                            source_ws[
                                                kg + p, vector_col : vector_col + VN
                                            ],
                                            w_scale.at(generation)[p, :],
                                        )
                                if ROW_SPLIT:
                                    if ACTIVATION_SCALE_MULTIPLIER == GROUP_SIZE / 2.0:
                                        T.copy(
                                            source_ws[
                                                kg : kg + valid_groups,
                                                col + 64 : col + BN,
                                            ],
                                            w_scale.at(generation)[:valid_groups, :64],
                                        )
                                        T.copy(
                                            source_ws[
                                                kg : kg + valid_groups, col : col + 64
                                            ],
                                            w_scale.at(generation)[:valid_groups, 64:],
                                        )
                                    else:
                                        for p in T.unroll(valid_groups):
                                            T.copy(
                                                source_ws[
                                                    kg + p, vector_col : vector_col + VN
                                                ],
                                                w_scale.at(generation)[p, :],
                                            )
                        with T.Vector() as sid, T.Stage(3, name="reduce"):
                            for p in T.unroll(valid_groups):
                                if ROW_SPLIT:
                                    if ACTIVATION_SCALE_MULTIPLIER == GROUP_SIZE / 2.0:
                                        scaled = w_scale.at(generation)[p, :]
                                    else:
                                        T.mul(
                                            w_scale.at(generation)[p, 64:],
                                            GROUP_SIZE
                                            / (2.0 * ACTIVATION_SCALE_MULTIPLIER),
                                            out=row_sw[0, :64],
                                        )
                                        T.mul(
                                            w_scale.at(generation)[p, :64],
                                            GROUP_SIZE
                                            / (2.0 * ACTIVATION_SCALE_MULTIPLIER),
                                            out=row_sw[0, 64:],
                                        )
                                        scaled = row_sw[0, :]
                                    T.brcb(a_scale.at(generation)[p, :], out=broadcast)
                                    T.mul_row_blocks(
                                        scaled, broadcast, out=row_coeff[:VM, :]
                                    )
                                    T.fma(
                                        row_part.at(generation)[p, :, :64],
                                        row_coeff[:VM, 64:],
                                        accum=row_total[0, :, :],
                                    )
                                    T.fma(
                                        row_part.at(generation)[p, :, 64:],
                                        row_coeff[:VM, :64],
                                        accum=row_total[1, :, :],
                                    )
                                else:
                                    if ACTIVATION_SCALE_MULTIPLIER == GROUP_SIZE / 2.0:
                                        ws = w_scale.at(generation)[p, :]
                                    else:
                                        ws = T.mul(
                                            w_scale.at(generation)[p, :],
                                            GROUP_SIZE
                                            / (2.0 * ACTIVATION_SCALE_MULTIPLIER),
                                            out=col_sw,
                                        )
                                    coeff = T.mul(
                                        ws[None, :],
                                        a_scale.at(generation)[p, :VM][:, None],
                                        out=col_coeff[0:VM, :],
                                        scratch=broadcast,
                                    )
                                    T.fma(
                                        col_part.at(generation)[
                                            p * VM : (p + 1) * VM, :
                                        ],
                                        coeff,
                                        accum=col_total,
                                    )
                            if ROW_SPLIT == False:
                                if kg + valid_groups == K // GROUP_SIZE:
                                    result = T.cast(col_total, out=col_output)
                                    T.copy(
                                        result,
                                        destination[
                                            row : row + VM,
                                            col + sid * VN : col + (sid + 1) * VN,
                                        ],
                                        valid_rows=mvalid,
                                    )
                if ROW_SPLIT:
                    with T.Vector() as sid:
                        output_row = row + sid * VM
                        for half in T.unroll(2):
                            result = T.cast(row_total[half, :, :], out=row_output)
                            T.copy(
                                result,
                                destination[
                                    output_row : output_row + VM,
                                    col + half * 64 : col + (half + 1) * 64,
                                ],
                            )


@T.inline
def _gemm_macro(
    A, W, AS, WS, C, group, M, N, K, GROUPS, GROUP_SIZE, ACTIVATION_SCALE_MULTIPLIER
):
    BRIDGE_SLOTS = 4
    assert GROUP_SIZE == 128 or GROUP_SIZE == 256, "group128/256 required"
    assert N > 0 and N % 256 == 0, "complete 256x256 macro tiles required"
    assert K > 0 and K % GROUP_SIZE == 0, "group-aligned positive K required"
    assert BRIDGE_SLOTS == 2 or BRIDGE_SLOTS == 3 or BRIDGE_SLOTS == 4, (
        "two to four GM bridge slots required"
    )
    BM = 128
    BN = 128
    VM = 64
    a1 = T.alloc_l1((256, GROUP_SIZE), T.i8, slots=2)
    b1_left = T.alloc_l1((BN, GROUP_SIZE), T.i8, slots=2)
    b1_right = T.alloc_l1((BN, GROUP_SIZE), T.i8, slots=2)
    a0 = T.alloc_l0a((BM, GROUP_SIZE), T.i8, slots=2)
    b0 = T.alloc_l0b((GROUP_SIZE, BN), T.i8, slots=2)
    c0 = T.alloc_l0c((BM, BN), T.i32, slots=2)
    bridge = T.alloc_workspace((GROUPS, BRIDGE_SLOTS, 4, BM, BN), T.f16)
    part = T.alloc_ub((VM, BN), T.f16, slots=2)
    asc = T.alloc_ub((256,), T.f16, slots=2)
    wsc = T.alloc_ub((2, BN), T.f16, slots=2)
    # Keep the coefficient and FP32 accumulator bank phases separate.
    sw = T.alloc_ub((2, BN), T.f16)
    coeff = T.alloc_ub((VM + 1, BN), T.f16)
    brcb = T.alloc_ub((VM, 16), T.f16)
    z = T.alloc_ub((4, 2, VM, 64), T.f32)
    out = T.alloc_ub((VM, 64), T.bf16)
    with T.Vector():
        T.fill(z, 0)
    tiles = T.ceildiv(T.max((M // 256) * (N // 256) - group, 0), GROUPS)
    for generation in T.Dataflow(tiles * (K // GROUP_SIZE)):
        kg = generation % (K // GROUP_SIZE)
        tile = group + (generation // (K // GROUP_SIZE)) * GROUPS
        row = tile // (N // 256) * 256
        col = tile % (N // 256) * 256
        with T.Cube(), T.Stage(0, name="import"):
            with T.CopyGroup():
                av = T.copy(
                    A[row : row + 256, kg * GROUP_SIZE : (kg + 1) * GROUP_SIZE],
                    a1.at(generation),
                )
                w_left = T.copy(
                    W[col : col + BN, kg * GROUP_SIZE : (kg + 1) * GROUP_SIZE],
                    b1_left.at(generation),
                )
                w_right = T.copy(
                    W[
                        col + BN : col + 2 * BN,
                        kg * GROUP_SIZE : (kg + 1) * GROUP_SIZE,
                    ],
                    b1_right.at(generation),
                )
        with T.Cube(), T.Stage(1, name="cube"):
            for im in T.unroll(2):
                aa = T.copy(av[im * BM : (im + 1) * BM, :], a0.at(im))
                for jn in T.unroll(2):
                    if im == 0:
                        wv = w_left if jn == 0 else w_right
                        bb = T.copy(
                            wv,
                            b0.at(jn),
                            transpose=True,
                        )
                    else:
                        bb = b0.at(jn)
                    p = im * 2 + jn
                    T.matmul(aa, bb, accum=c0.at(p), unit_flag=3)
                    T.copy(
                        c0.at(p),
                        bridge[group, generation % BRIDGE_SLOTS, p, :, :],
                        dequant_scale=2.0 / GROUP_SIZE,
                        unit_flag=3,
                    )
        with T.Vector() as sid, T.Stage(2, name="reduce"):
            if kg == 0:
                T.fill(z, 0)
            T.copy(AS[kg, row : row + 256], asc.at(generation))
            for jn in T.unroll(2):
                T.copy(
                    WS[kg, col + jn * BN + 64 : col + (jn + 1) * BN],
                    wsc.at(generation)[jn, :64],
                )
                T.copy(
                    WS[kg, col + jn * BN : col + jn * BN + 64],
                    wsc.at(generation)[jn, 64:],
                )
            # Acquire the last FIX first; return the first-overwritten
            # plane last. Pipe prefixes then cover all four micro tiles.
            for micro in T.unroll(4):
                p = 3 - micro
                im = p // 2
                jn = p % 2
                T.copy(
                    bridge[
                        group,
                        generation % BRIDGE_SLOTS,
                        p,
                        sid * VM : (sid + 1) * VM,
                        :,
                    ],
                    part.at(p),
                )
                if ACTIVATION_SCALE_MULTIPLIER == GROUP_SIZE / 2.0:
                    scaled = wsc.at(generation)[jn, :]
                else:
                    scaled = T.mul(
                        wsc.at(generation)[jn, :],
                        GROUP_SIZE / (2.0 * ACTIVATION_SCALE_MULTIPLIER),
                        out=sw[0, :],
                    )
                T.brcb(
                    asc.at(generation)[im * BM + sid * VM : im * BM + (sid + 1) * VM],
                    out=brcb,
                )
                T.mul_row_blocks(scaled, brcb, out=coeff[:VM, :])
                T.fma(part.at(p)[:, :64], coeff[:VM, 64:], accum=z[p, 0, :, :])
                T.fma(part.at(p)[:, 64:], coeff[:VM, :64], accum=z[p, 1, :, :])
                if kg == K // GROUP_SIZE - 1:
                    for half in T.unroll(2):
                        result = T.cast(z[p, half, :, :], out=out)
                        T.copy(
                            result,
                            C[
                                row + im * BM + sid * VM : row
                                + im * BM
                                + (sid + 1) * VM,
                                col + jn * BN + half * 64 : col
                                + jn * BN
                                + (half + 1) * 64,
                            ],
                        )


@jit(disjoint_external=True)
def w8a8_group(
    A: T.Tensor((M, K), T.i8),
    W: T.Tensor((N, K), T.i8, layout=WEIGHT_LAYOUT),
    AS: T.Tensor((K // GROUP_SIZE, M), T.f16),
    WS: T.Tensor((K // GROUP_SIZE, N), T.f16),
    C: T.Tensor((M, N), OUT_DTYPE, access="write", write_disjoint=True),
    M: T.i64(minimum=1),
    N: T.constexpr = 8192,
    K: T.constexpr = 8192,
    BM: T.constexpr = 16,
    BN: T.constexpr = 128,
    GROUPS: T.constexpr = 20,
    WEIGHT_LAYOUT: T.constexpr = "linear",
    OUT_DTYPE: T.constexpr = "bf16",
    PACK: T.constexpr = 4,
    PART_SLOTS: T.constexpr = 1,
    C0_SLOTS: T.constexpr = 2,
    B0_SLOTS: T.constexpr = 2,
    GROUP_SIZE: T.constexpr = 128,
    ACTIVATION_SCALE_MULTIPLIER: T.constexpr = 1.0,
    BRIDGE_SLOTS: T.constexpr = 2,
    IMPLEMENTATION: T.constexpr = "blocked",
):
    with T.Kernel(GROUPS, kind="mixed") as group:
        if IMPLEMENTATION == "tiled":
            _gemm_macro(
                A,
                W,
                AS,
                WS,
                C,
                group,
                M,
                N,
                K,
                GROUPS,
                GROUP_SIZE,
                ACTIVATION_SCALE_MULTIPLIER,
            )
        else:
            _gemm_blocked(
                A,
                W,
                AS,
                WS,
                C,
                group,
                M,
                N,
                K,
                GROUPS,
                GROUP_SIZE,
                ACTIVATION_SCALE_MULTIPLIER,
                BM,
                BN,
                OUT_DTYPE,
                PACK,
                PART_SLOTS,
                C0_SLOTS,
                B0_SLOTS,
                BRIDGE_SLOTS,
                1,
                False,
            )


@jit(disjoint_external=True)
def w8a8_batched(
    A: T.Tensor((BATCHES, M, K), T.i8),
    W: T.Tensor((BATCHES * N, K), T.i8, layout=WEIGHT_LAYOUT),
    AS: T.Tensor((BATCHES, K // GROUP_SIZE, M), T.f16),
    WS: T.Tensor((K // GROUP_SIZE, BATCHES * N), T.f16),
    C: T.Tensor((M, BATCHES, N), T.bf16, access="write", write_disjoint=True),
    M: T.i64(minimum=1),
    BATCHES: T.constexpr = 8,
    N: T.constexpr = 1024,
    K: T.constexpr = 4096,
    BM: T.constexpr = 16,
    BN: T.constexpr = 256,
    GROUPS: T.constexpr = 20,
    WEIGHT_LAYOUT: T.constexpr = "NZ",
    PACK: T.constexpr = 4,
    PART_SLOTS: T.constexpr = 2,
    C0_SLOTS: T.constexpr = 2,
    B0_SLOTS: T.constexpr = 1,
    GROUP_SIZE: T.constexpr = 256,
    ACTIVATION_SCALE_MULTIPLIER: T.constexpr = 128.0,
    BRIDGE_SLOTS: T.constexpr = 2,
):
    with T.Kernel(GROUPS, kind="mixed") as group:
        _gemm_blocked(
            A,
            W,
            AS,
            WS,
            C,
            group,
            M,
            N,
            K,
            GROUPS,
            GROUP_SIZE,
            ACTIVATION_SCALE_MULTIPLIER,
            BM,
            BN,
            "bf16",
            PACK,
            PART_SLOTS,
            C0_SLOTS,
            B0_SLOTS,
            BRIDGE_SLOTS,
            BATCHES,
            True,
        )
