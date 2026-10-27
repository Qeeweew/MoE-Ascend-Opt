"""V4.1 mHC: exact FP32 projection; BF16 stream state/handoffs.

The tiny 4x4 Sinkhorn permutation/broadcast is a separate native operator.
No compiler extensions or precomputed projection inputs are required.
"""
from __future__ import annotations

from ascendflow import language as N

# ruff: noqa: F821


@N.prim_func(disjoint_external=True)
def mhc_project(
    Residual: N.Tensor((M, 4, 5120), N.bf16),
    Fn: N.Tensor((24, 20480), N.f32),
    Partial: N.Tensor((M, 40, 32), N.f32, access="write", write_disjoint=True),
    M: N.i64,
    GROUPS: N.constexpr = 40,
):
    with N.Kernel(GROUPS, kind="vector") as group:
        raw = N.alloc_ub((512,), N.bf16)
        x = N.alloc_ub((512,), N.f32)
        weight = N.alloc_ub((512,), N.f32)
        product = N.alloc_ub((512,), N.f32)
        scratch = N.alloc_ub((8,), N.f32)
        stat = N.alloc_ub((8,), N.f32)
        record = N.alloc_ub((32,), N.f32)
        for task in N.serial(N.ceildiv(N.max(0, M * 40 - group), GROUPS)):
            job = group + task * GROUPS
            row = job // 40
            part = job % 40
            stream = part // 10
            start = (part % 10) * 512
            N.copy(Residual[row, stream, start : start + 512], raw)
            N.cast(raw, out=x)
            N.fill(record, 0.0)
            N.mul(x, x, out=product)
            N.reduce_sum(product, axis=0, scratch=scratch, out=stat[:1],
                         order="r64_then_native_merge")
            sumsq = N.load_scalar(stat[:1])
            N.store_scalar(sumsq, out=record[24:25])
            for coefficient in N.serial(24):
                N.copy(Fn[coefficient, part * 512 : (part + 1) * 512], weight)
                N.mul(x, weight, out=product)
                N.reduce_sum(product, axis=0, scratch=scratch, out=stat[:1],
                             order="r64_then_native_merge")
                value = N.load_scalar(stat[:1])
                N.store_scalar(value, out=record[coefficient : coefficient + 1])
            N.copy(record, Partial[row, part, :])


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
        raw = N.alloc_ub((4, 5120), N.bf16)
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
            # One complete DMA per token. Distinct stream planes avoid nested
            # raw-buffer WAR reuse across the stream loop and outer token loop.
            N.copy(Residual[row, :, :], raw)
            N.cast(raw[0, :], out=total)
            if Initial == 0:
                initial_pre = N.load_scalar(PreviousPre[row, 0:1])
                N.mul(total, initial_pre, out=total)
                for stream in N.serial(1, 4):
                    N.cast(raw[stream, :], out=value)
                    stream_pre = N.load_scalar(PreviousPre[row, stream : stream + 1])
                    N.mul(value, stream_pre, out=value)
                    N.add(total, value, out=total)
            # SGLang hc_combine returns BF16 before the main layer RMSNorm.
            # Preserve that rounding even though no intermediate GM is needed.
            N.cast(total, out=rounded)
            N.cast(rounded, out=value)
            N.mul(value, value, out=work)
            N.reduce_sum(work[:2560], axis=0, scratch=scratch, out=stat[:1],
                         order="r64_then_native_merge")
            N.reduce_sum(work[2560:], axis=0, scratch=scratch, out=stat[8:9],
                         order="r64_then_native_merge")
            N.add(stat[:1], stat[8:9], out=stat[:1])
            N.mul(stat[:1], 1.0 / 5120, out=stat[:1])
            N.add(stat[:1], NORM_EPS, out=stat[:1])
            N.add(stat[:1], 0.0, out=stat[8:9])
            N.rsqrt(stat[:1], out=stat[:1])
            # dav-2201 vrsqrt is an approximation. Refine in FP32 rather
            # than letting its bias move a large fraction of BF16 outputs.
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


@N.prim_func(disjoint_external=True)
def mhc_post(
    X: N.Tensor((M, 5120), N.bf16),
    Residual: N.Tensor((M, 4, 5120), N.bf16),
    Post: N.Tensor((M, 4), N.f32),
    Comb: N.Tensor((M, 4, 4), N.f32),
    Out: N.Tensor((M, 4, 5120), N.bf16, access="write", write_disjoint=True),
    M: N.i64,
    GROUPS: N.constexpr = 40,
):
    with N.Kernel(GROUPS, kind="vector") as group:
        raw = N.alloc_ub((512,), N.bf16)
        packed = N.alloc_ub((512,), N.bf16)
        streams = N.alloc_ub((4, 512), N.f32)
        x = N.alloc_ub((512,), N.f32)
        total = N.alloc_ub((512,), N.f32)
        work = N.alloc_ub((512,), N.f32)
        for task in N.serial(N.ceildiv(N.max(0, M * 10 - group), GROUPS)):
            job = group + task * GROUPS
            row = job // 10
            start = (job % 10) * 512
            N.copy(X[row, start : start + 512], raw)
            N.cast(raw, out=x)
            for stream in N.serial(4):
                N.copy(Residual[row, stream, start : start + 512], raw)
                N.cast(raw, out=streams[stream, :])
            for destination in N.serial(4):
                first_comb = N.load_scalar(Comb[row, 0, destination : destination + 1])
                N.mul(streams[0, :], first_comb, out=total)
                for source in N.serial(1, 4):
                    source_comb = N.load_scalar(Comb[row, source, destination : destination + 1])
                    N.mul(streams[source, :], source_comb, out=work)
                    N.add(total, work, out=total)
                post_value = N.load_scalar(Post[row, destination : destination + 1])
                N.mul(x, post_value, out=work)
                N.add(total, work, out=total)
                N.cast(total, out=packed)
                N.copy(packed, Out[row, destination, start : start + 512])


@N.prim_func(disjoint_external=True)
def mhc_collapse(
    Residual: N.Tensor((M, 4, 5120), N.f32),
    PreviousPre: N.Tensor((M, 4), N.f32),
    Out: N.Tensor((M, 5120), N.bf16, access="write", write_disjoint=True),
    M: N.i64,
    GROUPS: N.constexpr = 40,
):
    """SGLang's final head boundary, before the separate model RMSNorm.

    The upstream caller explicitly converts the flattened BF16 stream state
    to FP32.  Consume that representation directly and round only the collapsed
    rows; this keeps the head separate without copying the whole model loop.
    """
    with N.Kernel(GROUPS, kind="vector") as group:
        streams = N.alloc_ub((4, 5120), N.f32)
        total = N.alloc_ub((5120,), N.f32)
        work = N.alloc_ub((5120,), N.f32)
        rounded = N.alloc_ub((5120,), N.bf16)
        for task in N.serial(N.ceildiv(N.max(0, M - group), GROUPS)):
            row = group + task * GROUPS
            N.copy(Residual[row, :, :], streams)
            first = N.load_scalar(PreviousPre[row, 0:1])
            N.mul(streams[0, :], first, out=total)
            for stream in N.serial(1, 4):
                factor = N.load_scalar(PreviousPre[row, stream : stream + 1])
                N.mul(streams[stream, :], factor, out=work)
                N.add(total, work, out=total)
            N.cast(total, out=rounded)
            N.copy(rounded, Out[row, :])
