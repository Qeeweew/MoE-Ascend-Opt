"""IEEE FP32 mHC projection with resident L1 weights and a bounded C/V ring.

For each K partition the Cube keeps Fn in L1 while streaming token tiles.
Two AIVs losslessly convert BF16 inputs, accumulate RMS square sums and merge
Cube products. Projection/SquareSum are fully overwritten padded FP32 outputs;
the input and product rings are reused across all M and K iterations.
A runtime K split fills otherwise idle Cube groups when there are few row
tiles; the same dataflow computes every split, including SPLITS=1.
"""

from __future__ import annotations

from ascendflow import jit
from ascendflow import language as N

# ruff: noqa: F821


@jit(disjoint_external=True)
def mhc_project(
    Residual: N.Tensor((M, (4 * D)), N.bf16),
    Fn: N.Tensor((24, (4 * D)), N.f32),
    Projection: N.Tensor((SPLITS, ROWS, 32), N.f32, access="read_write"),
    SquareSum: N.Tensor((SPLITS, ROWS), N.f32, access="read_write"),
    Inputs: N.Tensor((GROUPS, SLOTS, BM, PK), N.f32, access="write"),
    Products: N.Tensor((GROUPS, SLOTS, BM, 32), N.f32, access="write"),
    M: N.i64,
    ROWS: N.i64,
    SPLITS: N.i64,
    D: N.constexpr,
    BM: N.constexpr = 128,
    PK: N.constexpr = 2048,
    BK: N.constexpr = 256,
    CK: N.constexpr = 64,
    VR: N.constexpr = 8,
    MR: N.constexpr = 32,
    GROUPS: N.constexpr = 20,
    SLOTS: N.constexpr = 2,
    L1_SLOTS: N.constexpr = 2,
    PREFETCH: N.constexpr = 1,
):
    with N.Kernel(GROUPS, kind="mixed") as group:
        assert BM % 32 == 0 and BK % 64 == 0 and (4 * D) % PK == 0
        assert PK % BK == 0 and (BM // 2) % VR == 0 and (BM // 2) % MR == 0
        assert VR % 8 == 0 and BK % CK == 0 and CK % 8 == 0 and SLOTS >= 2
        inputs = N.slotted_view(Inputs[group, :, :, :])
        products = N.slotted_view(Products[group, :, :, :])
        a1 = N.alloc_l1((BM, BK), N.f32, slots=L1_SLOTS)
        b1 = N.alloc_l1((32, PK), N.f32)
        a0 = N.alloc_l0a((BM, CK), N.f32, slots=2)
        b0 = N.alloc_l0b((CK, 32), N.f32, slots=2)
        c0 = N.alloc_l0c((BM, 32), N.f32)
        raw = N.alloc_ub((VR, PK), N.bf16)
        converted = N.alloc_ub((VR, PK), N.f32)
        squared = N.alloc_ub((VR, PK), N.f32)
        partial = N.alloc_ub((VR * (PK // 8 + (PK // 64 if PK > 512 else 0)),), N.f32)
        row_sum = N.alloc_ub((VR,), N.f32)
        square_sum = N.alloc_ub((BM // 2,), N.f32)
        product_in = N.alloc_ub((MR, 32), N.f32)
        projection_sum = N.alloc_ub((BM // 2, 32), N.f32)
        with N.Cube():
            # Define padding once; all later updates preserve the last 8 rows.
            N.copy(Fn[:, :PK], b1, valid_rows=24, pad_value=0)
        tiles = N.ceildiv(M, BM)
        split_count = N.max(1, N.min(SPLITS, GROUPS))
        tile_groups = N.max(1, GROUPS // split_count)
        split = group // tile_groups
        row_group = group % tile_groups
        # Unused groups have no panel iterations. All peers use the same
        # count; each (split, row) has exactly one producer.
        panel_count = N.ceildiv(N.max(0, (4 * D) // PK - split), split_count)
        active = N.min(1, N.max(0, split_count - split))
        for panel_task in N.serial(panel_count * active):
            panel = split + panel_task * split_count
            with N.Cube():
                N.copy(Fn[:, panel * PK : (panel + 1) * PK], b1[:24, :])
            for task in N.Dataflow(
                N.ceildiv(N.max(0, tiles - row_group), tile_groups),
                issue_order={"cube": ("products",), "vector": ("prepare", "merge")},
            ):
                row = (row_group + task * tile_groups) * BM
                with N.Vector() as lane, N.Stage(0, name="prepare"):
                    if panel_task == 0:
                        N.fill(square_sum, 0.0)
                    else:
                        N.copy(
                            SquareSum[
                                split,
                                row + lane * (BM // 2) : row + (lane + 1) * (BM // 2),
                            ],
                            square_sum,
                        )
                    vector_k = panel * PK
                    for block in N.Pipelined(
                        BM // 2 // VR, issue_order=("publish", "cast", "load")
                    ):
                        local = lane * (BM // 2) + block * VR
                        with N.Stage(0, name="load"):
                            vector_start = row + local
                            valid = N.min(VR, N.max(0, M - vector_start))
                            if row + BM <= M:
                                N.copy(
                                    Residual[
                                        vector_start : vector_start + VR,
                                        vector_k : vector_k + PK,
                                    ],
                                    raw,
                                )
                            else:
                                N.fill(raw, 0.0)
                                N.copy(
                                    Residual[
                                        vector_start : vector_start + VR,
                                        vector_k : vector_k + PK,
                                    ],
                                    raw,
                                    valid_rows=valid,
                                )
                        with N.Stage(1, name="cast"):
                            N.cast(raw, out=converted)
                        with N.Stage(2, name="publish"):
                            # Both consumers read converted. There is no
                            # unnecessary MTE3->V wait before the square.
                            N.copy(converted, inputs.at(task)[local : local + VR, :])
                            N.mul(converted, converted, out=squared)
                            N.reduce_sum(
                                squared,
                                axis=1,
                                out=row_sum,
                                scratch=partial,
                                order="block8_then_packed_merge",
                            )
                            N.add(
                                square_sum[block * VR : (block + 1) * VR],
                                row_sum,
                                out=square_sum[block * VR : (block + 1) * VR],
                            )
                    N.copy(
                        square_sum,
                        SquareSum[
                            split, row + lane * (BM // 2) : row + (lane + 1) * (BM // 2)
                        ],
                    )
                with N.Cube(), N.Stage(0, name="products"):
                    for part in N.Pipelined(PK // BK, issue_order=("load", "compute")):
                        with N.Stage(0, name="load"):
                            av = N.copy(
                                inputs.at(task)[:, part * BK : (part + 1) * BK],
                                a1.at(part),
                            )
                        with N.Stage(PREFETCH, name="compute"):
                            for chunk in N.unroll(BK // CK):
                                aa = N.copy(
                                    av[:, chunk * CK : (chunk + 1) * CK],
                                    a0.slot(chunk % 2),
                                )
                                weight_k = part * BK + chunk * CK
                                bb = N.copy(
                                    b1[:, weight_k : weight_k + CK],
                                    b0.slot(chunk % 2),
                                    transpose=True,
                                )
                                N.matmul(
                                    aa,
                                    bb,
                                    accum=c0,
                                    initialize=part == 0 if chunk == 0 else False,
                                )
                    N.copy(c0, products.at(task))
                with N.Vector() as lane, N.Stage(1, name="merge"):
                    if panel_task == 0:
                        N.fill(projection_sum, 0.0)
                    else:
                        N.copy(
                            Projection[
                                split,
                                row + lane * (BM // 2) : row + (lane + 1) * (BM // 2),
                                :,
                            ],
                            projection_sum,
                        )
                    for merge_row in N.serial(BM // 2 // MR):
                        merge_start = lane * (BM // 2) + merge_row * MR
                        N.copy(
                            products.at(task)[merge_start : merge_start + MR, :],
                            product_in,
                        )
                        N.add(
                            projection_sum[merge_row * MR : (merge_row + 1) * MR, :],
                            product_in,
                            out=projection_sum[
                                merge_row * MR : (merge_row + 1) * MR, :
                            ],
                        )
                    N.copy(
                        projection_sum,
                        Projection[
                            split,
                            row + lane * (BM // 2) : row + (lane + 1) * (BM // 2),
                            :,
                        ],
                    )


@jit(disjoint_external=True)
def mhc_project_vector(
    Residual: N.Tensor((M, (4 * D)), N.bf16),
    Fn: N.Tensor((24, (4 * D)), N.f32),
    Projection: N.Tensor((SPLITS, ROWS, 32), N.f32, access="write"),
    SquareSum: N.Tensor((SPLITS, ROWS), N.f32, access="write"),
    M: N.i64,
    ROWS: N.i64,
    D: N.constexpr,
    SPLITS: N.constexpr = 10,
    PK: N.constexpr = 2048,
    BM: N.constexpr = 128,
):
    """Small-M IEEE FP32 GEMV, preserving the general path's K-split ABI.

    Each vector core owns eight columns of one K split. Fn remains FP32;
    BF16 residuals convert losslessly before products and tree reductions.
    Column and row padding has a single writer and is initialized here.
    Rows are tiled without a batch limit. The wrapper selects this geometry
    for small M; the ten-way K partition is fixed to V4.1's width.
    """
    with N.Kernel(((4 * D) // PK) * 3, kind="vector") as group:
        assert SPLITS * PK == 4 * D
        split = group // 3
        column = (group % 3) * 8
        weights = N.alloc_ub((8, PK), N.f32)
        raw = N.alloc_ub((PK,), N.bf16)
        value = N.alloc_ub((PK,), N.f32)
        products = N.alloc_ub((8, PK), N.f32)
        partial = N.alloc_ub((8 * (PK // 8 + PK // 64),), N.f32)
        output = N.alloc_ub((BM, 8), N.f32)
        squares = N.alloc_ub((BM,), N.f32)
        stat = N.alloc_ub((8,), N.f32)
        N.copy(Fn[column : column + 8, split * PK : (split + 1) * PK], weights)
        for tile in N.serial(N.ceildiv(M, BM)):
            N.fill(output, 0.0)
            N.fill(squares, 0.0)
            for row in N.serial(N.min(BM, M - tile * BM)):
                N.copy(Residual[tile * BM + row, split * PK : (split + 1) * PK], raw)
                N.cast(raw, out=value)
                # dav-2201's column-broadcast repeat stride cannot encode K2048.
                # Whole contiguous row multiplies keep that hardware limit explicit.
                for feature in N.unroll(8):
                    N.mul(weights[feature, :], value, out=products[feature, :])
                N.reduce_sum(
                    products,
                    axis=1,
                    out=output[row, :],
                    scratch=partial,
                    order="block8_then_packed_merge",
                )
                if group % 3 == 0:
                    N.mul(value, value, out=products[0, :])
                    N.reduce_sum(
                        products[0, :],
                        axis=0,
                        out=stat[:1],
                        scratch=partial[: PK // 64],
                        order="r64_then_native_merge",
                    )
                    N.store_scalar(N.load_scalar(stat[:1]), out=squares[row : row + 1])
            N.copy(
                output,
                Projection[split, tile * BM : (tile + 1) * BM, column : column + 8],
            )
            if group % 3 == 0:
                N.copy(squares, SquareSum[split, tile * BM : (tile + 1) * BM])
                N.fill(output, 0.0)
                N.copy(output, Projection[split, tile * BM : (tile + 1) * BM, 24:32])
