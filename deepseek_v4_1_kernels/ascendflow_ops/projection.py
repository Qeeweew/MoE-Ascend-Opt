"""V4.1 BF16 projections with dynamic token counts and explicit output dtype."""

from __future__ import annotations

from ascendflow import language as N
from examples.moe.grouped_gemm import compute_expert

# ruff: noqa: F821


@N.prim_func(disjoint_external=True)
def dense_projection(
    X: N.Tensor((M, K), N.bf16),
    W: N.Tensor((1, K, COLUMNS), N.bf16),
    Y: N.Tensor((M, COLUMNS), OUT_DTYPE, access="write", write_disjoint=True),
    M: N.i64,
    K: N.constexpr,
    COLUMNS: N.constexpr,
    OUT_DTYPE: N.constexpr = "bf16",
    BM: N.constexpr = 16,
    BN: N.constexpr = 128,
    BK: N.constexpr = 256,
    CK: N.constexpr = 64,
    GROUPS: N.constexpr = 20,
):
    with N.Kernel(GROUPS, kind="cube") as group:
        assert K > 0 and COLUMNS > 0 and K % 16 == 0 and COLUMNS % 16 == 0, (
            "whole Cube columns"
        )
        assert OUT_DTYPE == "bf16" or OUT_DTYPE == "f32", "explicit BF16/FP32 epilogue"
        assert BM % 16 == 0 and BN % 16 == 0 and BK % CK == 0 and CK % 16 == 0, (
            "Cube tiles"
        )
        a1 = N.alloc_l1((BM, BK), N.bf16, slots=2)
        b1 = N.alloc_l1((BK, BN), N.bf16, slots=2)
        a0 = N.alloc_l0a((BM, CK), N.bf16, slots=2)
        b0 = N.alloc_l0b((CK, BN), N.bf16, slots=2)
        c0 = N.alloc_l0c((BM, BN), N.f32)
        compute_expert(
            (X, W, Y),
            (a1, b1, a0, b0, c0),
            (0, group, GROUPS, 0, M),
            (K, COLUMNS, BM, BN, BK, CK, 8),
            False,
            "normal",
        )


@N.prim_func(disjoint_external=True)
def wo_a_projection(
    X: N.Tensor((M, GROUP_COUNT, K), N.bf16),
    W: N.Tensor((GROUP_COUNT, RANK, K), N.bf16),
    Y: N.Tensor((M, GROUP_COUNT, RANK), N.bf16, access="write", write_disjoint=True),
    M: N.i64,
    GROUP_COUNT: N.constexpr,
    K: N.constexpr,
    RANK: N.constexpr,
    BM: N.constexpr = 128,
    BN: N.constexpr = 256,
    BK: N.constexpr = 256,
    CK: N.constexpr = 64,
    GROUPS: N.constexpr = 20,
):
    with N.Kernel(GROUPS, kind="cube") as group:
        assert GROUP_COUNT > 0 and K % BK == 0 and RANK % BN == 0, (
            "complete wo_a K/N panels"
        )
        assert BM % 16 == 0 and BN % 16 == 0 and BK % CK == 0 and CK % 16 == 0, (
            "Cube tiles"
        )
        a1 = N.alloc_l1((BM, BK), N.bf16, slots=2)
        b1 = N.alloc_l1((BN, BK), N.bf16, slots=2)
        a0 = N.alloc_l0a((BM, CK), N.bf16, slots=2)
        b0 = N.alloc_l0b((CK, BN), N.bf16, slots=2)
        c0 = N.alloc_l0c((BM, BN), N.f32)
        MTILES = N.ceildiv(M, BM)
        NTILES = RANK // BN
        for task in N.serial(
            N.ceildiv(N.max(0, GROUP_COUNT * MTILES * NTILES - group), GROUPS)
        ):
            tile = group + task * GROUPS
            expert = tile // (MTILES * NTILES)
            local = tile % (MTILES * NTILES)
            row, column = (local // NTILES) * BM, (local % NTILES) * BN
            valid = N.min(BM, M - row)
            for panel in N.Pipelined(K // BK, issue_order=("load", "compute")):
                k = panel * BK
                with N.Stage(0, name="load"), N.CopyGroup(name="wo_a_inputs"):
                    av = N.copy(
                        X[row : row + BM, expert, k : k + BK],
                        a1.at(panel),
                        valid_rows=valid,
                        pad_value=0,
                    )
                    bv = N.copy(
                        W[expert, column : column + BN, k : k + BK], b1.at(panel)
                    )
                with N.Stage(1, name="compute"):
                    for chunk in N.unroll(BK // CK):
                        aa = N.copy(av[:, chunk * CK : (chunk + 1) * CK], a0.at(chunk))
                        bb = N.copy(
                            bv[:, chunk * CK : (chunk + 1) * CK],
                            b0.at(chunk),
                            transpose=True,
                        )
                        N.matmul(
                            aa,
                            bb,
                            accum=c0,
                            initialize=panel == 0 if chunk == 0 else False,
                        )
                    if panel == K // BK - 1:
                        N.copy(
                            c0,
                            Y[row : row + BM, expert, column : column + BN],
                            valid_rows=valid,
                        )
