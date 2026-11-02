"""Signed INT4 group32 x FP16, sharing the MXFP4 panel/Cube pipeline."""

from __future__ import annotations

from ascendflow import jit
from ascendflow import language as T

from deepseek_v4_1_kernels.ascendflow_ops.mxfp4 import (
    allocate_buffers,
    gemm_rows,
    grouped_gemm,
)

# ruff: noqa: F821


@jit(disjoint_external=True)
def int4_gemm(
    A: T.Tensor((M, K), T.f16),
    P: T.Tensor((K * N // 8,), T.i32),
    S: T.Tensor((K * N // 32,), T.f16),
    C: T.Tensor((M, N), T.f16, access="write", write_disjoint=True, cache=OUTPUT_CACHE),
    M: T.i64,
    N: T.constexpr = 4608,
    K: T.constexpr = 5120,
    BM: T.constexpr = 16,
    BN: T.constexpr = 256,
    CK: T.constexpr = 64,
    GROUPS: T.constexpr = 0,
    OUTPUT_CACHE: T.constexpr = "normal",
    DECODE_SLOTS: T.constexpr = 1,
    PANEL_K: T.constexpr = 256,
    MICRO_K: T.constexpr = 64,
    UNIT_FLAG: T.constexpr = True,
):
    """C = A @ half(q * S).T; q in [-8,7], no zero point, FP32 accumulation.

    P has exactly the MXFP4 v2 N-inner layout, but contains actual signed
    integers. S has the S2 layout and stores the actual group32 scale.
    """
    groups = T.get_core_num("mixed") if GROUPS == 0 else GROUPS
    with T.Kernel(groups, kind="mixed") as group:
        assert N > 0 and K > 0, "positive weight dimensions required"
        assert PANEL_K >= 32 and PANEL_K <= 512 and PANEL_K % 32 == 0, (
            "group32 storage panels up to 512"
        )
        assert K % PANEL_K == 0 and N % BN == 0, "complete K/N tiles required"
        assert BM % 16 == 0 and (BN == 64 or BN == 128 or BN == 256), (
            "whole Cube tiles required"
        )
        assert CK % 16 == 0 and PANEL_K % CK == 0, "whole Cube K chunks required"
        vk = PANEL_K // 2 if BN <= 128 else PANEL_K
        assert MICRO_K % 16 == 0 and vk % MICRO_K == 0, "whole decode tiles required"
        workspace, buffers = allocate_buffers(
            groups, K, N, BM, BN, CK, PANEL_K, MICRO_K, DECODE_SLOTS, True, True
        )
        gemm_rows(
            (A, P, S, C, workspace),
            buffers,
            (group, groups, 0, M, group),
            (K, N, BM, BN, CK, PANEL_K, MICRO_K, 1, True, PANEL_K),
            UNIT_FLAG,
            True,
        )


@jit(disjoint_external=True)
def int4_grouped_gemm(
    A: T.Tensor((capacity, K), T.f16),
    P: T.Tensor((E, K * N // 8), T.i32),
    S2: T.Tensor((E, K * N // 32), T.f16),
    Routing: T.Tensor((routing_size,), T.i64),
    C: T.Tensor(
        (capacity, N), T.f16, access="write", write_disjoint=True, cache=OUTPUT_CACHE
    ),
    capacity: T.i64,
    routing_size: T.i64,
    E: T.constexpr,
    K: T.constexpr,
    N: T.constexpr,
    PANEL_K: T.constexpr = 256,
    STEP_K: T.constexpr = 0,
    BM: T.constexpr = 16,
    BN: T.constexpr = 128,
    CK: T.constexpr = 64,
    MICRO_K: T.constexpr = 128,
    DECODE_SLOTS: T.constexpr = 2,
    OUTPUT_CACHE: T.constexpr = "bypass",
    IS_METADATA: T.constexpr = True,
):
    """Same routing/layout as MXFP4 GMM; S2 stores actual INT4 scales S."""
    grouped_gemm(
        A,
        P,
        S2,
        Routing,
        C,
        capacity,
        routing_size,
        E,
        K,
        N,
        PANEL_K,
        STEP_K,
        BM,
        BN,
        CK,
        MICRO_K,
        DECODE_SLOTS,
        IS_METADATA,
        True,
    )
