"""V4.1 BF16 projections with dynamic token counts and explicit output dtype."""

from __future__ import annotations

from ascendflow import jit
from ascendflow import language as T

# ruff: noqa: F821


@T.inline
def compute_panel(inputs, buffers, coordinates, geometry, boundaries, UNIT_FLAG):
    X, W, Y = inputs
    a1, b1, a0, b0, c0 = buffers
    expert, panel, row, column, k, valid = coordinates
    BM, BK, CK, nvalid, kvalid = geometry
    first, last, cache_bypass = boundaries
    with T.Stage(0, name="load"), T.CopyGroup(name="panels"):
        av = T.copy(
            X[row : row + BM, k : k + kvalid],
            a1.at(panel),
            valid_rows=None if UNIT_FLAG else valid,
            pad_value=0,
        )
        bv = T.copy(
            W[expert, k : k + kvalid, column : column + nvalid],
            b1.at(panel),
            pad_value=0,
            cache_bypass=cache_bypass,
        )
    with T.Stage(1, name="compute"):
        for chunk in T.unroll(BK // CK):
            flag = 0
            if UNIT_FLAG:
                flag = (3 if last else 2) if chunk == BK // CK - 1 else 2
            slot = panel * (BK // CK) + chunk
            aa = T.copy(av[:, chunk * CK : (chunk + 1) * CK], a0.at(slot))
            bb = T.copy(bv[chunk * CK : (chunk + 1) * CK, :], b0.at(slot))
            T.matmul(
                aa,
                bb,
                accum=c0,
                initialize=first if chunk == 0 else False,
                unit_flag=flag,
            )
            if chunk == BK // CK - 1:  # noqa: SIM102
                if last:
                    T.copy(
                        c0[:, : T.ceildiv(nvalid, 16) * 16],
                        Y[row : row + BM, column : column + nvalid],
                        valid_rows=None if UNIT_FLAG else T.min(BM, T.max(0, valid)),
                        unit_flag=3 if UNIT_FLAG else 0,
                    )


@T.inline
def tile_coordinates(index, mtiles, ntiles, SWIZZLE):
    mi, ni = index // ntiles, index % ntiles
    if SWIZZLE > 1:  # noqa: SIM102
        if mtiles > 5:
            # Each M/N window is a cyclic column permutation for every row.
            mbase = (index // (SWIZZLE * ntiles)) * SWIZZLE
            height = T.min(SWIZZLE, mtiles - mbase)
            relative = index % (SWIZZLE * ntiles)
            nbase = (relative // (height * SWIZZLE)) * SWIZZLE
            width = T.min(SWIZZLE, ntiles - nbase)
            local = relative % (height * SWIZZLE)
            mi = mbase + local % height
            ni = nbase + (local // height + local % height) % width
    return mi, ni


@T.inline
def compute_expert_impl(
    inputs, buffers, coordinates, geometry, UNIT_FLAG, WEIGHT_CACHE
):
    expert, group, workers, begin, end = coordinates
    K, N, BM, BN, BK, CK, SWIZZLE = geometry
    mtiles = T.ceildiv(T.max(0, end - begin), BM)
    cache_bypass = False
    if WEIGHT_CACHE == "auto":
        cache_bypass = mtiles == 1
    if K % BK == 0 and N % BN == 0:
        # Continue the two-slot K pipeline across output tiles.
        ntiles, panels = N // BN, K // BK
        tiles = T.ceildiv(T.max(0, mtiles * ntiles - group), workers)
        for panel in T.Pipelined(tiles * panels, issue_order=("load", "compute")):
            index = group + (panel // panels) * workers
            mi, ni = tile_coordinates(index, mtiles, ntiles, SWIZZLE)
            row, column = begin + mi * BM, ni * BN
            compute_panel(
                inputs,
                buffers,
                (
                    expert,
                    panel,
                    row,
                    column,
                    (panel % panels) * BK,
                    T.min(BM, end - row),
                ),
                (BM, BK, CK, BN, BK),
                (panel % panels == 0, panel % panels == panels - 1, cache_bypass),
                UNIT_FLAG,
            )
    else:
        # Unaligned output rows keep all columns with the same owner.
        for nbase, ntiles, nvalid in T.tile_ranges(N, BN):
            count = mtiles * ntiles if N % BN == 0 else mtiles
            for tile in T.serial(T.ceildiv(T.max(0, count - group), workers)):
                index = group + tile * workers
                mi, ni = tile_coordinates(index, mtiles, ntiles, SWIZZLE)
                row = begin + (mi if N % BN == 0 else index) * BM
                first_column = nbase + ni * BN if N % BN == 0 else nbase
                for col in T.serial(1 if N % BN == 0 else ntiles):
                    column = first_column + col * BN
                    for kbase, panels, kvalid in T.tile_ranges(K, BK):
                        for panel in T.Pipelined(
                            panels, issue_order=("load", "compute")
                        ):
                            compute_panel(
                                inputs,
                                buffers,
                                (
                                    expert,
                                    panel,
                                    row,
                                    column,
                                    kbase + panel * BK,
                                    T.min(BM, end - row),
                                ),
                                (BM, BK, CK, nvalid, kvalid),
                                (
                                    (panel == 0) if kbase == 0 else False,
                                    (panel == panels - 1)
                                    if kbase + panels * BK >= K
                                    else False,
                                    cache_bypass,
                                ),
                                UNIT_FLAG,
                            )


@T.inline
def compute_expert(inputs, buffers, coordinates, geometry, UNIT_FLAG, WEIGHT_CACHE):
    _expert, _group, _workers, begin, end = coordinates
    _K, N, BM, BN, _BK, _CK, _SWIZZLE = geometry
    if UNIT_FLAG and N % BN == 0:
        # Partial experts keep the explicit row-prefix access/event protocol.
        if (end - begin) % BM == 0:
            compute_expert_impl(
                inputs, buffers, coordinates, geometry, True, WEIGHT_CACHE
            )
        else:
            compute_expert_impl(
                inputs, buffers, coordinates, geometry, False, WEIGHT_CACHE
            )
    else:
        compute_expert_impl(inputs, buffers, coordinates, geometry, False, WEIGHT_CACHE)


@jit(disjoint_external=True)
def dense_projection(
    X: T.Tensor((M, K), T.bf16),
    W: T.Tensor((1, K, COLUMNS), T.bf16),
    Y: T.Tensor((M, COLUMNS), OUT_DTYPE, access="write", write_disjoint=True),
    M: T.i64,
    K: T.constexpr,
    COLUMNS: T.constexpr,
    OUT_DTYPE: T.constexpr = "bf16",
    BM: T.constexpr = 16,
    BN: T.constexpr = 128,
    BK: T.constexpr = 256,
    CK: T.constexpr = 64,
    GROUPS: T.constexpr = 20,
):
    with T.Kernel(GROUPS, kind="cube") as group:
        assert K > 0 and COLUMNS > 0 and K % 16 == 0 and COLUMNS % 16 == 0, (
            "whole Cube columns"
        )
        assert OUT_DTYPE == "bf16" or OUT_DTYPE == "f32", "explicit BF16/FP32 epilogue"
        assert BM % 16 == 0 and BN % 16 == 0 and BK % CK == 0 and CK % 16 == 0, (
            "Cube tiles"
        )
        a1 = T.alloc_l1((BM, BK), T.bf16, slots=2)
        b1 = T.alloc_l1((BK, BN), T.bf16, slots=2)
        a0 = T.alloc_l0a((BM, CK), T.bf16, slots=2)
        b0 = T.alloc_l0b((CK, BN), T.bf16, slots=2)
        c0 = T.alloc_l0c((BM, BN), T.f32)
        compute_expert(
            (X, W, Y),
            (a1, b1, a0, b0, c0),
            (0, group, GROUPS, 0, M),
            (K, COLUMNS, BM, BN, BK, CK, 8),
            False,
            "normal",
        )


@jit(disjoint_external=True)
def wo_a_projection(
    X: T.Tensor((M, GROUP_COUNT, K), T.bf16),
    W: T.Tensor((GROUP_COUNT, RANK, K), T.bf16),
    Y: T.Tensor((M, GROUP_COUNT, RANK), T.bf16, access="write", write_disjoint=True),
    M: T.i64,
    GROUP_COUNT: T.constexpr,
    K: T.constexpr,
    RANK: T.constexpr,
    BM: T.constexpr = 128,
    BN: T.constexpr = 256,
    BK: T.constexpr = 256,
    CK: T.constexpr = 64,
    GROUPS: T.constexpr = 20,
):
    with T.Kernel(GROUPS, kind="cube") as group:
        assert GROUP_COUNT > 0 and K % BK == 0 and RANK % BN == 0, (
            "complete wo_a K/N panels"
        )
        assert BM % 16 == 0 and BN % 16 == 0 and BK % CK == 0 and CK % 16 == 0, (
            "Cube tiles"
        )
        a1 = T.alloc_l1((BM, BK), T.bf16, slots=2)
        b1 = T.alloc_l1((BN, BK), T.bf16, slots=2)
        a0 = T.alloc_l0a((BM, CK), T.bf16, slots=2)
        b0 = T.alloc_l0b((CK, BN), T.bf16, slots=2)
        c0 = T.alloc_l0c((BM, BN), T.f32)
        MTILES = T.ceildiv(M, BM)
        NTILES = RANK // BN
        for task in T.serial(
            T.ceildiv(T.max(0, GROUP_COUNT * MTILES * NTILES - group), GROUPS)
        ):
            tile = group + task * GROUPS
            expert = tile // (MTILES * NTILES)
            local = tile % (MTILES * NTILES)
            row, column = (local // NTILES) * BM, (local % NTILES) * BN
            valid = T.min(BM, M - row)
            for panel in T.Pipelined(K // BK, issue_order=("load", "compute")):
                k = panel * BK
                with T.Stage(0, name="load"), T.CopyGroup(name="wo_a_inputs"):
                    av = T.copy(
                        X[row : row + BM, expert, k : k + BK],
                        a1.at(panel),
                        valid_rows=valid,
                        pad_value=0,
                    )
                    bv = T.copy(
                        W[expert, column : column + BN, k : k + BK], b1.at(panel)
                    )
                with T.Stage(1, name="compute"):
                    for chunk in T.unroll(BK // CK):
                        aa = T.copy(av[:, chunk * CK : (chunk + 1) * CK], a0.at(chunk))
                        bb = T.copy(
                            bv[:, chunk * CK : (chunk + 1) * CK],
                            b0.at(chunk),
                            transpose=True,
                        )
                        T.matmul(
                            aa,
                            bb,
                            accum=c0,
                            initialize=panel == 0 if chunk == 0 else False,
                        )
                    if panel == K // BK - 1:
                        T.copy(
                            c0,
                            Y[row : row + BM, expert, column : column + BN],
                            valid_rows=valid,
                        )
