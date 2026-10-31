"""Vectorize independent mHC statistics over eight token rows.

Source-major [4,R,8] storage keeps every Sinkhorn row/column normalization
contiguous. Projection and square-sum inputs use the MHC operator's padded
row contract; only real output rows are written.
"""

from __future__ import annotations

from ascendflow import jit
from ascendflow import language as N

# ruff: noqa: F821 - captured constexpr annotation names.
NEG_INF = float("-inf")


@jit(disjoint_external=True)
def mhc_reduce_stats_batched(
    Projection: N.Tensor((SPLITS, ROWS, 32), N.f32),
    SquareSum: N.Tensor((SPLITS, ROWS), N.f32),
    Scale: N.Tensor((3,), N.f32),
    Base: N.Tensor((24,), N.f32),
    Pre: N.Tensor((M, 4), N.f32, access="write", write_disjoint=True),
    Post: N.Tensor((M, 4), N.f32, access="write", write_disjoint=True),
    Comb: N.Tensor((M, 4, 4), N.f32, access="write", write_disjoint=True),
    M: N.i64,
    ROWS: N.i64,
    SPLITS: N.i64,
    D: N.constexpr = 5120,
    RMS_EPS: N.constexpr = 1e-20,
    R: N.constexpr = 8,
    GROUPS: N.constexpr = 40,
):
    with N.Kernel(GROUPS, kind="vector") as group:
        accumulator = N.alloc_ub((R, 64), N.f32)
        projected = N.alloc_ub((R, 64), N.f32)
        squares = N.alloc_ub((R,), N.f32)
        split_squares = N.alloc_ub((R,), N.f32)
        inverse = N.alloc_ub((R,), N.f32)
        ones = N.alloc_ub((R,), N.f32)
        base = N.alloc_ub((64,), N.f32)
        gates = N.alloc_ub((2 * R, 8), N.f32)
        gate_work = N.alloc_ub((2 * R, 8), N.f32)
        biases = N.alloc_ub((2 * R, 8), N.f32)
        matrix = N.alloc_ub((4 * R, 8), N.f32)
        rowstat = N.alloc_ub((4 * R,), N.f32)
        broadcast = N.alloc_ub((4 * R, 8), N.f32)
        column = N.alloc_ub((R, 8), N.f32)
        scratch = N.alloc_ub((4 * R,), N.f32)
        N.fill(base, 0.0)
        N.copy(Base, base[:24])
        N.fill(projected, 0.0)
        pre_scale = N.load_scalar(Scale[:1])
        post_scale = N.load_scalar(Scale[1:2])
        comb_scale = N.load_scalar(Scale[2:3])
        N.fill(ones, 1.0)
        N.fill(gate_work, 1.0)
        N.fill(gates, 0.0)
        N.fill(biases, 0.0)
        for local in N.serial(R):
            for kind in N.unroll(2):
                for coefficient in N.unroll(4):
                    index = kind * 4 + coefficient
                    bias = N.load_scalar(base[index : index + 1])
                    N.store_scalar(
                        bias,
                        out=biases[kind * R + local, coefficient : coefficient + 1],
                    )
        for task in N.serial(N.ceildiv(N.max(0, N.ceildiv(M, R) - group), GROUPS)):
            first = (group + task * GROUPS) * R
            N.fill(accumulator, 0.0)
            N.copy(Projection[0, first : first + R, :], accumulator[:, :32])
            N.copy(SquareSum[0, first : first + R], squares)
            for split in N.serial(1, SPLITS):
                N.copy(Projection[split, first : first + R, :], projected[:, :32])
                N.add(accumulator, projected, out=accumulator)
                N.copy(SquareSum[split, first : first + R], split_squares)
                N.add(squares, split_squares, out=squares)
            N.mul(squares, 1.0 / (4 * D), out=squares)
            N.add(squares, RMS_EPS, out=squares)
            N.sqrt(squares, out=squares)
            N.div(ones, squares, out=inverse)
            N.mul(accumulator, inverse[:, None], out=accumulator, scratch=column)
            N.fill(matrix, NEG_INF)
            N.copy(accumulator[:, :8], gates[:R, :])
            for local in N.serial(R):
                for coefficient in N.unroll(4):
                    index = 4 + coefficient
                    value = N.load_scalar(accumulator[local, index : index + 1])
                    N.store_scalar(
                        value, out=gates[R + local, coefficient : coefficient + 1]
                    )
            for local in N.serial(R):
                N.mul(
                    accumulator[local, 8:24], comb_scale, out=accumulator[local, 8:24]
                )
            N.add(accumulator, base[None, :], out=accumulator)
            for local in N.serial(R):
                for source in N.unroll(4):
                    for destination in N.unroll(4):
                        index = 8 + 4 * source + destination
                        value = N.load_scalar(accumulator[local, index : index + 1])
                        N.store_scalar(
                            value,
                            out=matrix[
                                source * R + local, destination : destination + 1
                            ],
                        )
            N.mul(gates[:R, :], pre_scale, out=gates[:R, :])
            N.mul(gates[R : 2 * R, :], post_scale, out=gates[R : 2 * R, :])
            N.add(gates, biases, out=gates)
            N.mul(gates, -1.0, out=gates)
            N.exp(gates, out=gates)
            N.add(gates, 1.0, out=gates)
            N.div(gate_work, gates, out=gates)
            N.add(gates[:R, :], 1e-6, out=gates[:R, :])
            N.mul(gates[R : 2 * R, :], 2.0, out=gates[R : 2 * R, :])
            N.reduce_max(
                matrix,
                axis=1,
                out=rowstat,
                scratch=scratch,
                order="block8_then_packed_merge",
            )
            N.brcb(rowstat, out=broadcast)
            N.sub(matrix, broadcast, out=matrix)
            N.exp(matrix, out=matrix)
            N.reduce_sum(
                matrix,
                axis=1,
                out=rowstat,
                scratch=scratch,
                order="block8_then_packed_merge",
            )
            N.brcb(rowstat, out=broadcast)
            N.div(matrix, broadcast, out=matrix)
            for local in N.serial(4 * R):
                N.add(matrix[local, :4], 1e-6, out=matrix[local, :4])
            N.add(matrix[:R, :], matrix[R : 2 * R, :], out=column)
            N.add(column, matrix[2 * R : 3 * R, :], out=column)
            N.add(column, matrix[3 * R : 4 * R, :], out=column)
            N.add(column, 1e-6, out=column)
            for source in N.unroll(4):
                N.div(
                    matrix[source * R : (source + 1) * R, :],
                    column,
                    out=matrix[source * R : (source + 1) * R, :],
                )
            for iteration in N.serial(19):
                N.reduce_sum(
                    matrix,
                    axis=1,
                    out=rowstat,
                    scratch=scratch,
                    order="block8_then_packed_merge",
                )
                N.add(rowstat, 1e-6, out=rowstat)
                N.brcb(rowstat, out=broadcast)
                N.div(matrix, broadcast, out=matrix)
                N.add(matrix[:R, :], matrix[R : 2 * R, :], out=column)
                N.add(column, matrix[2 * R : 3 * R, :], out=column)
                N.add(column, matrix[3 * R : 4 * R, :], out=column)
                N.add(column, 1e-6, out=column)
                for source in N.unroll(4):
                    N.div(
                        matrix[source * R : (source + 1) * R, :],
                        column,
                        out=matrix[source * R : (source + 1) * R, :],
                    )
            for local in N.serial(N.min(R, M - first)):
                N.copy(gates[local, :8], Pre[first + local, :])
                N.copy(gates[R + local, :], Post[first + local, :])
                for source in N.unroll(4):
                    N.copy(
                        matrix[source * R + local, :], Comb[first + local, source, :]
                    )
