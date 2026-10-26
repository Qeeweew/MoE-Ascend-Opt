"""Nested UB reuse regression: preserve the original mHC single-buffer program."""

from __future__ import annotations

from ascendflow import language as N

# ruff: noqa: F821


@N.prim_func(disjoint_external=True)
def mhc_combine_norm(
    Residual: N.Tensor((M, 4, 5120), N.bf16),
    PreviousPre: N.Tensor((M, 4), N.f32),
    NormWeight: N.Tensor((5120,), N.f32),
    Out: N.Tensor((M, 5120), N.bf16, access="write", write_disjoint=True),
    M: N.i64,
    Initial: N.i64,
    NORM_EPS: N.constexpr = 1e-20,
    GROUPS: N.constexpr = 40,
):
    with N.Kernel(GROUPS, kind="vector") as group:
        raw = N.alloc_ub((5120,), N.bf16)
        rounded = N.alloc_ub((5120,), N.bf16)
        value = N.alloc_ub((5120,), N.f32)
        total = N.alloc_ub((5120,), N.f32)
        work = N.alloc_ub((5120,), N.f32)
        weight = N.alloc_ub((5120,), N.f32)
        scratch = N.alloc_ub((40,), N.f32)
        stat = N.alloc_ub((24,), N.f32)
        N.copy(NormWeight, weight)
        for task in N.serial(N.ceildiv(N.max(0, M - group), GROUPS)):
            row = group + task * GROUPS
            N.copy(Residual[row, 0, :], raw)
            N.cast(raw, out=total)
            if Initial == 0:
                initial_pre = N.load_scalar(PreviousPre[row, 0:1])
                N.mul(total, initial_pre, out=total)
                for stream in N.serial(1, 4):
                    N.copy(Residual[row, stream, :], raw)
                    N.cast(raw, out=value)
                    stream_pre = N.load_scalar(PreviousPre[row, stream : stream + 1])
                    N.mul(value, stream_pre, out=value)
                    N.add(total, value, out=total)
            N.cast(total, out=rounded)
            N.cast(rounded, out=value)
            N.mul(value, value, out=work)
            N.reduce_sum(
                work[:2560],
                axis=0,
                scratch=scratch,
                out=stat[:1],
                order="r64_then_native_merge",
            )
            N.reduce_sum(
                work[2560:],
                axis=0,
                scratch=scratch,
                out=stat[8:9],
                order="r64_then_native_merge",
            )
            N.add(stat[:1], stat[8:9], out=stat[:1])
            N.mul(stat[:1], 1.0 / 5120, out=stat[:1])
            N.add(stat[:1], NORM_EPS, out=stat[:1])
            N.add(stat[:1], 0.0, out=stat[8:9])
            N.rsqrt(stat[:1], out=stat[:1])
            for refinement in N.serial(2):
                N.mul(stat[:1], stat[:1], out=stat[16:17])
                N.mul(stat[16:17], stat[8:9], out=stat[16:17])
                N.mul(stat[16:17], -0.5, out=stat[16:17])
                N.add(stat[16:17], 1.5, out=stat[16:17])
                N.mul(stat[:1], stat[16:17], out=stat[:1])
            inverse = N.load_scalar(stat[:1])
            N.mul(value, inverse, out=work)
            N.mul(work, weight, out=work)
            N.cast(work, out=rounded)
            N.copy(rounded, Out[row, :])
