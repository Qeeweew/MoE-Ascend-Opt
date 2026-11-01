"""BF16 storage, explicit FP32 normalization and stable clipped SwiGLU."""

from __future__ import annotations

from ascendflow import jit
from ascendflow import language as N

# ruff: noqa: F821 - constexpr and runtime signature axes.


@jit(disjoint_external=True)
def rms_norm(
    X: N.Tensor((M, D), N.bf16),
    Weight: N.Tensor((D,), N.bf16),
    Y: N.Tensor((M, D), N.bf16, access="write", write_disjoint=True),
    M: N.i64,
    D: N.constexpr,
    EPS: N.constexpr = 1e-20,
    GROUPS: N.constexpr = 40,
):
    with N.Kernel(GROUPS, kind="vector") as group:
        assert D > 0 and D <= 8192 and D % 64 == 0 and EPS > 0.0, (
            "complete FP32 reduction lanes"
        )
        assert D <= 4096 or D % 128 == 0, "two equal complete reduction panels"
        REDUCE = D if D <= 4096 else D // 2
        PARTS = 1 if D <= 4096 else 2
        raw = N.alloc_ub((D,), N.bf16, slots=2)
        packed = N.alloc_ub((D,), N.bf16, slots=2)
        weight16 = N.alloc_ub((D,), N.bf16)
        weight = N.alloc_ub((D,), N.f32)
        value = N.alloc_ub((D,), N.f32)
        work = N.alloc_ub((D,), N.f32)
        partial = N.alloc_ub((N.ceildiv(D, 512) * 8,), N.f32)
        stat = N.alloc_ub((32,), N.f32)
        N.copy(Weight, weight16)
        N.cast(weight16, out=weight)
        for task in N.Pipelined(
            N.ceildiv(N.max(0, M - group), GROUPS),
            issue_order=("store", "load", "compute"),
        ):
            row = group + task * GROUPS
            with N.Stage(0, name="load"):
                loaded = N.copy(X[row, :], raw.at(task))
            with N.Stage(1, name="compute"):
                N.cast(loaded, out=value)
                N.mul(value, value, out=work)
                for part in N.unroll(PARTS):
                    N.reduce_sum(
                        work[part * REDUCE : (part + 1) * REDUCE],
                        axis=0,
                        scratch=partial[: REDUCE // 64],
                        out=stat[part * 8 : part * 8 + 1],
                        order="r64_then_native_merge",
                    )
                if PARTS == 2:
                    N.add(stat[:1], stat[8:9], out=stat[:1])
                N.mul(stat[:1], 1.0 / D, out=stat[:1])
                N.add(stat[:1], EPS, out=stat[:1])
                N.mul(stat[:1], 1.0, out=stat[8:9])
                N.rsqrt(stat[:1], out=stat[:1])
                # Refine 910B's approximate vector rsqrt in FP32.
                N.mul(stat[:1], stat[:1], out=stat[16:17])
                N.mul(stat[16:17], stat[8:9], out=stat[16:17])
                N.mul(stat[16:17], -0.5, out=stat[16:17])
                N.add(stat[16:17], 1.5, out=stat[16:17])
                N.mul(stat[:1], stat[16:17], out=stat[:1])
                inverse = N.load_scalar(stat[:1])
                N.mul(value, inverse, out=work)
                N.mul(work, weight, out=work)
                normalized = N.cast(work, out=packed.at(task))
            with N.Stage(2, name="store"):
                N.copy(normalized, Y[row, :])


@N.inline
def clipped_swiglu_rows(Gate, Up, Y, M, D, CLAMP, GROUPS, group, PACKED):
    assert D > 0 and D % 64 == 0 and CLAMP > 0.0, (
        "whole vector lanes and positive clamp"
    )
    gate16 = N.alloc_ub((D,), N.bf16, slots=2)
    up16 = N.alloc_ub((D,), N.bf16, slots=2)
    packed = N.alloc_ub((D,), N.bf16, slots=2)
    gate = N.alloc_ub((D,), N.f32)
    up = N.alloc_ub((D,), N.f32)
    negative = N.alloc_ub((D,), N.f32)
    work = N.alloc_ub((D,), N.f32)
    exponential = N.alloc_ub((D,), N.f32)
    limit = N.alloc_ub((D,), N.f32)
    ones = N.alloc_ub((D,), N.f32)
    predicate = N.alloc_mask((D,))
    N.fill(limit, -CLAMP)
    N.fill(ones, 1.0)
    for task in N.Pipelined(
        N.ceildiv(N.max(0, M - group), GROUPS),
        issue_order=("store", "load", "compute"),
    ):
        row = group + task * GROUPS
        with N.Stage(0, name="load"):
            g = N.copy(Gate[row, :D], gate16.at(task))
            if PACKED:
                u = N.copy(Up[row, D : 2 * D], up16.at(task))
            else:
                u = N.copy(Up[row, :D], up16.at(task))
        with N.Stage(1, name="compute"):
            N.cast(g, out=gate)
            N.cast(u, out=up)
            # min(x,c) = -max(-x,-c); only gate's upper side is clamped.
            N.mul(gate, -1.0, out=negative)
            N.maximum(negative, limit, out=negative)
            N.mul(negative, -1.0, out=gate)
            N.maximum(up, limit, out=up)
            N.mul(up, -1.0, out=up)
            N.maximum(up, limit, out=up)
            N.mul(up, -1.0, out=up)
            # Both sigmoid branches use exp(-abs(g)), avoiding overflow
            # for large finite negative BF16 gate values.
            positive = N.compare(gate, 0.0, kind="ge", out=predicate)
            N.maximum(gate, negative, out=work)
            N.mul(work, -1.0, out=work)
            N.exp(work, out=exponential)
            N.add(exponential, 1.0, out=work)
            N.div(ones, work, out=negative)
            # Refine dav-2201's approximate reciprocal before the BF16
            # handoff; errors otherwise amplify in the shared down GEMM.
            N.mul(work, negative, out=work)
            N.mul(work, -1.0, out=work)
            N.add(work, 2.0, out=work)
            N.mul(negative, work, out=negative)
            N.mul(gate, negative, out=negative)
            N.mul(negative, exponential, out=work)
            N.where(positive, negative, work, out=work)
            N.mul(work, up, out=work)
            result = N.cast(work, out=packed.at(task))
        with N.Stage(2, name="store"):
            N.copy(result, Y[row, :])


@jit(disjoint_external=True)
def clipped_swiglu(
    Gate: N.Tensor((M, D), N.bf16),
    Up: N.Tensor((M, D), N.bf16),
    Y: N.Tensor((M, D), N.bf16, access="write", write_disjoint=True),
    M: N.i64,
    D: N.constexpr,
    CLAMP: N.constexpr = 10.0,
    GROUPS: N.constexpr = 40,
):
    with N.Kernel(GROUPS, kind="vector") as group:
        clipped_swiglu_rows(Gate, Up, Y, M, D, CLAMP, GROUPS, group, False)


@jit(disjoint_external=True)
def clipped_swiglu_packed(
    GateUp: N.Tensor((M, 2 * D), N.bf16),
    Y: N.Tensor((M, D), N.bf16, access="write", write_disjoint=True),
    M: N.i64,
    D: N.constexpr,
    CLAMP: N.constexpr = 10.0,
    GROUPS: N.constexpr = 40,
):
    with N.Kernel(GROUPS, kind="vector") as group:
        clipped_swiglu_rows(GateUp, GateUp, Y, M, D, CLAMP, GROUPS, group, True)


@N.inline
def mxfp4_swiglu_rows(GateUp, Y, M, D, CLAMP, GROUPS, group, ROWS):
    assert D > 0 and D % 32 == 0 and CLAMP > 0.0, (
        "whole vector lanes and positive clamp"
    )
    STRIDE = N.ceildiv(D, 64) * 64
    WIDTH = ROWS * STRIDE
    gate16 = N.alloc_ub((WIDTH,), N.f16, slots=2)
    up16 = N.alloc_ub((WIDTH,), N.f16, slots=2)
    packed = N.alloc_ub((WIDTH,), N.f16, slots=2)
    gate = N.alloc_ub((WIDTH,), N.f32)
    up = N.alloc_ub((WIDTH,), N.f32)
    negative = N.alloc_ub((WIDTH,), N.f32)
    work = N.alloc_ub((WIDTH,), N.f32)
    limit = N.alloc_ub((WIDTH,), N.f32)
    ones = N.alloc_ub((WIDTH,), N.f32)
    floor = N.alloc_ub((WIDTH,), N.f32)
    N.fill(limit, -CLAMP)
    N.fill(ones, 1.0)
    N.fill(floor, -80.0)
    if ROWS > 1:
        for slot in N.unroll(2):
            N.fill(gate16.at(slot), 0.0)
            N.fill(up16.at(slot), 0.0)
    for task in N.Pipelined(
        N.ceildiv(N.max(0, M - ROWS * group), ROWS * GROUPS),
        issue_order=("store", "load", "compute"),
    ):
        row = ROWS * (group + task * GROUPS)
        with N.Stage(0, name="load"):
            if ROWS == 1:
                N.copy(GateUp[row, :D], gate16.at(task)[:D])
                N.copy(GateUp[row, D : 2 * D], up16.at(task)[:D])
                if STRIDE > D:
                    N.fill(gate16.at(task)[D:STRIDE], 0.0)
                    N.fill(up16.at(task)[D:STRIDE], 0.0)
            else:
                for lane in N.unroll(ROWS):
                    if row + lane < M:
                        N.copy(
                            GateUp[row + lane, :D],
                            gate16.at(task)[lane * STRIDE : lane * STRIDE + D],
                        )
                        N.copy(
                            GateUp[row + lane, D : 2 * D],
                            up16.at(task)[lane * STRIDE : lane * STRIDE + D],
                        )
                        if STRIDE > D:
                            N.fill(
                                gate16.at(task)[
                                    lane * STRIDE + D : (lane + 1) * STRIDE
                                ],
                                0.0,
                            )
                            N.fill(
                                up16.at(task)[lane * STRIDE + D : (lane + 1) * STRIDE],
                                0.0,
                            )
                    else:
                        N.fill(
                            gate16.at(task)[lane * STRIDE : (lane + 1) * STRIDE], 0.0
                        )
                        N.fill(up16.at(task)[lane * STRIDE : (lane + 1) * STRIDE], 0.0)
            g, u = gate16.at(task), up16.at(task)
        with N.Stage(1, name="compute"):
            N.cast(g, out=gate)
            N.cast(u, out=up)
            # For any finite FP16 up, gates below -80 already round to zero
            # at the FP16 output boundary. This bound keeps exp(-gate) finite.
            N.maximum(gate, floor, out=gate)
            # min(x,c) = -max(-x,-c).
            N.mul(gate, -1.0, out=negative)
            N.maximum(negative, limit, out=negative)
            N.mul(negative, -1.0, out=gate)
            N.maximum(up, limit, out=up)
            N.mul(up, -1.0, out=up)
            N.maximum(up, limit, out=up)
            N.mul(up, -1.0, out=up)
            N.exp(negative, out=work)
            N.add(work, 1.0, out=work)
            N.div(ones, work, out=negative)
            # Refine dav-2201's approximate reciprocal before the FP16
            # handoff; errors otherwise amplify in the shared down GEMM.
            N.mul(work, negative, out=work)
            N.mul(work, -1.0, out=work)
            N.add(work, 2.0, out=work)
            N.mul(negative, work, out=negative)
            N.mul(gate, negative, out=work)
            N.mul(work, up, out=work)
            N.cast(work, out=packed.at(task)[:WIDTH])
        with N.Stage(2, name="store"):
            for lane in N.unroll(ROWS):
                if row + lane < M:
                    N.copy(
                        packed.at(task)[lane * STRIDE : lane * STRIDE + D],
                        Y[row + lane, :],
                    )


@jit(disjoint_external=True)
def mxfp4_swiglu(
    GateUp: N.Tensor((M, 2 * D), N.f16),
    Y: N.Tensor((M, D), N.f16, access="write", write_disjoint=True),
    M: N.i64,
    D: N.constexpr,
    CLAMP: N.constexpr = 10.0,
    GROUPS: N.constexpr = 0,
    ROWS_PER_TASK: N.constexpr = 1,
):
    groups = N.get_core_num("vector") if GROUPS == 0 else GROUPS
    with N.Kernel(groups, kind="vector") as group:
        mxfp4_swiglu_rows(GateUp, Y, M, D, CLAMP, groups, group, ROWS_PER_TASK)


@jit(disjoint_external=True)
def mxfp4_swiglu_prefix(
    GateUp: N.Tensor((M, 2 * D), N.f16),
    Rows: N.Tensor((1,), N.i64),
    Y: N.Tensor((M, D), N.f16, access="write", write_disjoint=True),
    M: N.i64,
    D: N.constexpr,
    CLAMP: N.constexpr = 10.0,
    GROUPS: N.constexpr = 0,
    ROWS_PER_TASK: N.constexpr = 1,
):
    groups = N.get_core_num("vector") if GROUPS == 0 else GROUPS
    with N.Kernel(groups, kind="vector") as group:
        rows = N.load_index(Rows[:1], minimum=0, maximum=M)
        mxfp4_swiglu_rows(GateUp, Y, rows, D, CLAMP, groups, group, ROWS_PER_TASK)
