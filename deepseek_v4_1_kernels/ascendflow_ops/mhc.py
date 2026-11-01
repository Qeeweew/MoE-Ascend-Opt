"""V4.1 mHC: FP32 statistics and BF16 stream state/handoffs."""

from __future__ import annotations

from ascendflow import jit
from ascendflow import language as N

# ruff: noqa: F821
NEG_INF = float("-inf")


@N.inline
def reduce_triplet(
    Projection, SquareSum, Scale, Base, row, ROWS, SPLITS, D, RMS_EPS, buffers
):
    (
        accumulator,
        projected,
        base,
        gates,
        matrix,
        rowstat,
        broadcast,
        column,
        scratch,
        stat,
    ) = buffers
    N.copy(Base, base)
    N.copy(Projection[0, row, :], accumulator)
    square = N.load_scalar(SquareSum[0, row : row + 1])
    N.store_scalar(square, out=stat[:1])
    for split in N.serial(1, SPLITS):
        N.copy(Projection[split, row, :], projected)
        N.add(accumulator, projected, out=accumulator)
        split_square = N.load_scalar(SquareSum[split, row : row + 1])
        N.store_scalar(split_square, out=stat[8:9])
        N.add(stat[:1], stat[8:9], out=stat[:1])
    N.mul(stat[:1], 1.0 / (4 * D), out=stat[:1])
    N.add(stat[:1], RMS_EPS, out=stat[:1])
    N.sqrt(stat[:1], out=stat[:1])
    N.fill(stat[8:9], 1.0)
    N.div(stat[8:9], stat[:1], out=stat[:1])
    inverse = N.load_scalar(stat[:1])
    N.mul(accumulator, inverse, out=accumulator)
    # Pack sigmoid lanes in aligned blocks. Scalar copies touch exactly the
    # four live coefficients; no 32-byte over-read of a 16-byte GM row.
    N.fill(gates, 0.0)
    N.fill(projected[:16], 0.0)
    N.fill(matrix, 0.0)
    N.fill(matrix[:4, :], NEG_INF)
    for kind in N.unroll(2):
        factor = N.load_scalar(Scale[kind : kind + 1])
        for coefficient in N.unroll(4):
            value = N.load_scalar(
                accumulator[kind * 4 + coefficient : kind * 4 + coefficient + 1]
            )
            bias = N.load_scalar(
                base[kind * 4 + coefficient : kind * 4 + coefficient + 1]
            )
            N.store_scalar(
                value, out=gates[kind * 8 + coefficient : kind * 8 + coefficient + 1]
            )
            N.store_scalar(
                bias, out=projected[kind * 8 + coefficient : kind * 8 + coefficient + 1]
            )
        N.mul(
            gates[kind * 8 : kind * 8 + 8], factor, out=gates[kind * 8 : kind * 8 + 8]
        )
    N.add(gates, projected[:16], out=gates)
    N.mul(gates, -1.0, out=gates)
    N.exp(gates, out=gates)
    N.add(gates, 1.0, out=gates)
    N.fill(projected[:16], 1.0)
    N.div(projected[:16], gates, out=gates)
    N.add(gates[:8], 1e-6, out=gates[:8])
    N.mul(gates[8:], 2.0, out=gates[8:])
    factor = N.load_scalar(Scale[2:3])
    N.mul(accumulator[8:24], factor, out=accumulator[8:24])
    N.add(accumulator[8:24], base[8:24], out=accumulator[8:24])
    for source in N.unroll(4):
        for destination in N.unroll(4):
            index = 8 + source * 4 + destination
            value = N.load_scalar(accumulator[index : index + 1])
            N.store_scalar(value, out=matrix[source, destination : destination + 1])
    # Four live rows/columns in an 8x8 physical tile. Negative infinity
    # padding becomes exact zero after exp and never enters a live sum.
    N.reduce_max(
        matrix, axis=1, out=rowstat, scratch=scratch, order="block8_then_packed_merge"
    )
    N.brcb(rowstat, out=broadcast)
    N.sub(matrix, broadcast, out=matrix)
    N.exp(matrix, out=matrix)
    N.reduce_sum(
        matrix, axis=1, out=rowstat, scratch=scratch, order="block8_then_packed_merge"
    )
    N.brcb(rowstat, out=broadcast)
    N.div(matrix, broadcast, out=matrix)
    for source in N.unroll(4):
        N.add(matrix[source, :4], 1e-6, out=matrix[source, :4])
    N.add(matrix[0, :], matrix[1, :], out=column)
    N.add(column, matrix[2, :], out=column)
    N.add(column, matrix[3, :], out=column)
    N.add(column, 1e-6, out=column)
    for source in N.unroll(4):
        N.div(matrix[source, :], column, out=matrix[source, :])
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
        N.add(matrix[0, :], matrix[1, :], out=column)
        N.add(column, matrix[2, :], out=column)
        N.add(column, matrix[3, :], out=column)
        N.add(column, 1e-6, out=column)
        for source in N.unroll(4):
            N.div(matrix[source, :], column, out=matrix[source, :])


@jit(disjoint_external=True)
def mhc_reduce_stats(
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
    D: N.constexpr,
    RMS_EPS: N.constexpr = 1e-20,
    GROUPS: N.constexpr = 40,
):
    with N.Kernel(GROUPS, kind="vector") as group:
        accumulator = N.alloc_ub((32,), N.f32)
        projected = N.alloc_ub((32,), N.f32)
        base = N.alloc_ub((24,), N.f32)
        gates = N.alloc_ub((16,), N.f32)
        matrix = N.alloc_ub((8, 8), N.f32)
        rowstat = N.alloc_ub((8,), N.f32)
        broadcast = N.alloc_ub((8, 8), N.f32)
        column = N.alloc_ub((8,), N.f32)
        scratch = N.alloc_ub((8,), N.f32)
        stat = N.alloc_ub((16,), N.f32)
        for task in N.serial(N.ceildiv(N.max(0, M - group), GROUPS)):
            row = group + task * GROUPS
            reduce_triplet(
                Projection,
                SquareSum,
                Scale,
                Base,
                row,
                ROWS,
                SPLITS,
                D,
                RMS_EPS,
                (
                    accumulator,
                    projected,
                    base,
                    gates,
                    matrix,
                    rowstat,
                    broadcast,
                    column,
                    scratch,
                    stat,
                ),
            )
            N.copy(gates[:8], Pre[row, :])
            N.copy(gates[8:], Post[row, :])
            for source in N.unroll(4):
                N.copy(matrix[source, :], Comb[row, source, :])


@jit(disjoint_external=True)
def mhc_stats_post(
    Projection: N.Tensor((SPLITS, ROWS, 32), N.f32),
    SquareSum: N.Tensor((SPLITS, ROWS), N.f32),
    Scale: N.Tensor((3,), N.f32),
    Base: N.Tensor((24,), N.f32),
    X: N.Tensor((M, D), N.bf16),
    Residual: N.Tensor((M, 4, D), N.bf16),
    Pre: N.Tensor((M, 4), N.f32, access="write", write_disjoint=True),
    Post: N.Tensor((M, 4), N.f32, access="write", write_disjoint=True),
    Comb: N.Tensor((M, 4, 4), N.f32, access="write", write_disjoint=True),
    Out: N.Tensor((M, 4, D), N.bf16, access="write", write_disjoint=True),
    M: N.i64,
    ROWS: N.i64,
    SPLITS: N.i64,
    D: N.constexpr,
    TILE: N.constexpr = 1280,
    RMS_EPS: N.constexpr = 1e-20,
    GROUPS: N.constexpr = 40,
):
    """Replicate tiny coefficient work per D tile, keeping post parallel.

    Projection completes in the preceding launch. No core consumes another
    core's output in this launch; tile zero alone publishes the triplet.
    """
    with N.Kernel(GROUPS, kind="vector") as group:
        assert D % TILE == 0 and TILE % 64 == 0
        accumulator = N.alloc_ub((32,), N.f32)
        projected = N.alloc_ub((32,), N.f32)
        base = N.alloc_ub((24,), N.f32)
        gates = N.alloc_ub((16,), N.f32)
        matrix = N.alloc_ub((8, 8), N.f32)
        rowstat = N.alloc_ub((8,), N.f32)
        broadcast = N.alloc_ub((8, 8), N.f32)
        column = N.alloc_ub((8,), N.f32)
        scratch = N.alloc_ub((8,), N.f32)
        stat = N.alloc_ub((16,), N.f32)
        raw = N.alloc_ub((4, TILE), N.bf16)
        raw_x = N.alloc_ub((TILE,), N.bf16)
        streams = N.alloc_ub((4, TILE), N.f32)
        x = N.alloc_ub((TILE,), N.f32)
        total = N.alloc_ub((TILE,), N.f32)
        work = N.alloc_ub((TILE,), N.f32)
        packed = N.alloc_ub((TILE,), N.bf16)
        for task in N.serial(N.ceildiv(N.max(0, M * (D // TILE) - group), GROUPS)):
            job = group + task * GROUPS
            row = job // (D // TILE)
            tile = job % (D // TILE)
            start = tile * TILE
            reduce_triplet(
                Projection,
                SquareSum,
                Scale,
                Base,
                row,
                ROWS,
                SPLITS,
                D,
                RMS_EPS,
                (
                    accumulator,
                    projected,
                    base,
                    gates,
                    matrix,
                    rowstat,
                    broadcast,
                    column,
                    scratch,
                    stat,
                ),
            )
            if tile == 0:
                N.copy(gates[:8], Pre[row, :])
                N.copy(gates[8:], Post[row, :])
                for source in N.unroll(4):
                    N.copy(matrix[source, :], Comb[row, source, :])
            N.copy(Residual[row, :, start : start + TILE], raw)
            N.cast(raw, out=streams)
            N.copy(X[row, start : start + TILE], raw_x)
            N.cast(raw_x, out=x)
            for destination in N.unroll(4):
                factor = N.load_scalar(matrix[0, destination : destination + 1])
                N.mul(streams[0, :], factor, out=total)
                for source in N.unroll(3):
                    index = source + 1
                    coefficient = N.load_scalar(
                        matrix[index, destination : destination + 1]
                    )
                    N.mul(streams[index, :], coefficient, out=work)
                    N.add(total, work, out=total)
                post_value = N.load_scalar(gates[8 + destination : 9 + destination])
                N.mul(x, post_value, out=work)
                N.add(total, work, out=total)
                N.cast(total, out=packed)
                N.copy(packed, Out[row, destination, start : start + TILE])


@jit(disjoint_external=True)
def mhc_combine_norm(
    Residual: N.Tensor((M, 4, D), N.bf16),
    PreviousPre: N.Tensor((M, 4), N.f32),
    NormWeight: N.Tensor((D,), N.f32),
    Out: N.Tensor((M, D), N.bf16, access="write", write_disjoint=True),
    M: N.i64,
    Initial: N.i64,
    D: N.constexpr,
    NORM_EPS: N.constexpr = 1e-20,
    GROUPS: N.constexpr = 40,
):
    with N.Kernel(GROUPS, kind="vector") as group:
        assert D > 0 and D % 512 == 0
        raw = N.alloc_ub((4, D), N.bf16)
        rounded = N.alloc_ub((D,), N.bf16)
        value = N.alloc_ub((D,), N.f32)
        total = N.alloc_ub((D,), N.f32)
        work = N.alloc_ub((D,), N.f32)
        weight = N.alloc_ub((D,), N.f32)
        scratch = N.alloc_ub((N.ceildiv(D, 128),), N.f32)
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
            N.reduce_sum(
                work[: (D // 2)],
                axis=0,
                scratch=scratch,
                out=stat[:1],
                order="r64_then_native_merge",
            )
            N.reduce_sum(
                work[(D // 2) :],
                axis=0,
                scratch=scratch,
                out=stat[8:9],
                order="r64_then_native_merge",
            )
            N.add(stat[:1], stat[8:9], out=stat[:1])
            N.mul(stat[:1], 1.0 / D, out=stat[:1])
            N.add(stat[:1], NORM_EPS, out=stat[:1])
            N.sqrt(stat[:1], out=stat[:1])
            N.fill(stat[8:9], 1.0)
            N.div(stat[8:9], stat[:1], out=stat[:1])
            inverse = N.load_scalar(stat[:1])
            N.mul(value, inverse, out=work)
            N.mul(work, weight, out=work)
            N.cast(work, out=rounded)
            N.copy(rounded, Out[row, :])


@jit(disjoint_external=True)
def mhc_post(
    X: N.Tensor((M, D), N.bf16),
    Residual: N.Tensor((M, 4, D), N.bf16),
    Post: N.Tensor((M, 4), N.f32),
    Comb: N.Tensor((M, 4, 4), N.f32),
    Out: N.Tensor((M, 4, D), N.bf16, access="write", write_disjoint=True),
    M: N.i64,
    D: N.constexpr,
    GROUPS: N.constexpr = 40,
):
    with N.Kernel(GROUPS, kind="vector") as group:
        assert D > 0 and D % 512 == 0
        raw = N.alloc_ub((512,), N.bf16)
        packed = N.alloc_ub((512,), N.bf16)
        streams = N.alloc_ub((4, 512), N.f32)
        x = N.alloc_ub((512,), N.f32)
        total = N.alloc_ub((512,), N.f32)
        work = N.alloc_ub((512,), N.f32)
        for task in N.serial(N.ceildiv(N.max(0, M * (D // 512) - group), GROUPS)):
            job = group + task * GROUPS
            row = job // (D // 512)
            start = (job % (D // 512)) * 512
            N.copy(X[row, start : start + 512], raw)
            N.cast(raw, out=x)
            for stream in N.serial(4):
                N.copy(Residual[row, stream, start : start + 512], raw)
                N.cast(raw, out=streams[stream, :])
            for destination in N.serial(4):
                first_comb = N.load_scalar(Comb[row, 0, destination : destination + 1])
                N.mul(streams[0, :], first_comb, out=total)
                for source in N.serial(1, 4):
                    source_comb = N.load_scalar(
                        Comb[row, source, destination : destination + 1]
                    )
                    N.mul(streams[source, :], source_comb, out=work)
                    N.add(total, work, out=total)
                post_value = N.load_scalar(Post[row, destination : destination + 1])
                N.mul(x, post_value, out=work)
                N.add(total, work, out=total)
                N.cast(total, out=packed)
                N.copy(packed, Out[row, destination, start : start + 512])


@jit(disjoint_external=True)
def mhc_mean_packed(
    Residual: N.Tensor((M, 4, D), N.bf16),
    Packed: N.Tensor((M, 3 * D), N.bf16, access="read_write", write_disjoint=True),
    M: N.i64,
    Column: N.i64,
    D: N.constexpr,
    GROUPS: N.constexpr = 40,
):
    """Four-stream mean directly into one DSpark capture column."""
    TILE = 1280
    with N.Kernel(GROUPS, kind="vector") as group:
        assert D % TILE == 0
        raw = N.alloc_ub((4, TILE), N.bf16, slots=2)
        packed = N.alloc_ub((TILE,), N.bf16, slots=2)
        total = N.alloc_ub((TILE,), N.f32)
        value = N.alloc_ub((TILE,), N.f32)
        for task in N.Pipelined(
            N.ceildiv(N.max(0, M * (D // TILE) - group), GROUPS),
            issue_order=("store", "load", "compute"),
        ):
            job = group + task * GROUPS
            row = job // (D // TILE)
            start = (job % (D // TILE)) * TILE
            with N.Stage(0, name="load"):
                streams = N.copy(Residual[row, :, start : start + TILE], raw.at(task))
            with N.Stage(1, name="compute"):
                N.cast(streams[0, :], out=total)
                for stream in N.unroll(3):
                    N.cast(streams[stream + 1, :], out=value)
                    N.add(total, value, out=total)
                N.mul(total, 0.25, out=total)
                mean = N.cast(total, out=packed.at(task))
            with N.Stage(2, name="store"):
                offset = Column * D + start
                N.copy(mean, Packed[row, offset : offset + TILE])


@jit(disjoint_external=True)
def mhc_collapse(
    Residual: N.Tensor((M, 4, D), N.bf16),
    PreviousPre: N.Tensor((M, 4), N.f32),
    Out: N.Tensor((M, D), N.bf16, access="write", write_disjoint=True),
    M: N.i64,
    D: N.constexpr,
    GROUPS: N.constexpr = 40,
):
    """SGLang's final head boundary, before the separate model RMSNorm.

    Load the BF16 stream state directly, accumulate in FP32 in UB, and round
    only the collapsed rows. No full-size FP32 residual is materialized in HBM.
    """
    with N.Kernel(GROUPS, kind="vector") as group:
        assert D > 0 and D % 512 == 0
        packed = N.alloc_ub((4, D), N.bf16)
        streams = N.alloc_ub((4, D), N.f32)
        total = N.alloc_ub((D,), N.f32)
        work = N.alloc_ub((D,), N.f32)
        rounded = N.alloc_ub((D,), N.bf16)
        for task in N.serial(N.ceildiv(N.max(0, M - group), GROUPS)):
            row = group + task * GROUPS
            N.copy(Residual[row, :, :], packed)
            N.cast(packed, out=streams)
            first = N.load_scalar(PreviousPre[row, 0:1])
            N.mul(streams[0, :], first, out=total)
            for stream in N.serial(1, 4):
                factor = N.load_scalar(PreviousPre[row, stream : stream + 1])
                N.mul(streams[stream, :], factor, out=work)
                N.add(total, work, out=total)
            N.cast(total, out=rounded)
            N.copy(rounded, Out[row, :])


@jit(disjoint_external=True)
def mhc_post_combine_norm(
    X: N.Tensor((M, D), N.bf16),
    Residual: N.Tensor((M, 4, D), N.bf16),
    Pre: N.Tensor((M, 4), N.f32),
    Post: N.Tensor((M, 4), N.f32),
    Comb: N.Tensor((M, 16), N.f32),
    NormWeight: N.Tensor((D,), N.f32),
    Updated: N.Tensor((M, 4, D), N.bf16, access="write", write_disjoint=True),
    Out: N.Tensor((M, D), N.bf16, access="write", write_disjoint=True),
    M: N.i64,
    D: N.constexpr,
    NORM_EPS: N.constexpr = 1e-20,
    GROUPS: N.constexpr = 40,
):
    """Current post -> BF16 state -> current-pre collapse -> BF16 -> next norm.

    A complete row belongs to one AIV, so RMS needs no grid synchronization.
    Its current pre becomes the next connection's previous pre; no current
    mixing statistics or layer boundaries are recomputed here.
    """
    with N.Kernel(GROUPS, kind="vector") as group:
        HALF = D // 2
        assert D % 128 == 0 and D == 5120
        raw = N.alloc_ub((4, HALF), N.bf16)
        streams = N.alloc_ub((4, HALF), N.f32)
        raw_x = N.alloc_ub((HALF,), N.bf16)
        x = N.alloc_ub((HALF,), N.f32)
        total = N.alloc_ub((HALF,), N.f32)
        work = N.alloc_ub((HALF,), N.f32)
        mixed = N.alloc_ub((HALF,), N.f32)
        value = N.alloc_ub((HALF,), N.f32)
        packed = N.alloc_ub((HALF,), N.bf16)
        collapsed = N.alloc_ub((D,), N.bf16)
        weight = N.alloc_ub((D,), N.f32)
        pre = N.alloc_ub((8,), N.f32)
        post = N.alloc_ub((8,), N.f32)
        comb = N.alloc_ub((16,), N.f32)
        stat = N.alloc_ub((24,), N.f32)
        partial = N.alloc_ub((HALF // 64,), N.f32)
        N.copy(NormWeight, weight)
        for task in N.serial(N.ceildiv(N.max(0, M - group), GROUPS)):
            row = group + task * GROUPS
            # Four-element GM rows are 16 bytes: do not over-read them to
            # satisfy a 32-byte raw DMA. Each coefficient is read exactly once.
            for coefficient in N.serial(4):
                pre_scalar = N.load_scalar(Pre[row, coefficient : coefficient + 1])
                post_scalar = N.load_scalar(Post[row, coefficient : coefficient + 1])
                N.store_scalar(pre_scalar, out=pre[coefficient : coefficient + 1])
                N.store_scalar(post_scalar, out=post[coefficient : coefficient + 1])
            N.copy(Comb[row, :], comb)
            for part in N.unroll(2):
                start = part * HALF
                N.copy(Residual[row, :, start : start + HALF], raw)
                N.cast(raw, out=streams)
                N.copy(X[row, start : start + HALF], raw_x)
                N.cast(raw_x, out=x)
                for destination in N.unroll(4):
                    first_comb = N.load_scalar(comb[destination : destination + 1])
                    N.mul(streams[0, :], first_comb, out=total)
                    for source_index in N.unroll(3):
                        source = source_index + 1
                        source_comb = N.load_scalar(
                            comb[
                                source * 4 + destination : source * 4 + destination + 1
                            ]
                        )
                        N.mul(streams[source, :], source_comb, out=work)
                        N.add(total, work, out=total)
                    post_value = N.load_scalar(post[destination : destination + 1])
                    N.mul(x, post_value, out=work)
                    N.add(total, work, out=total)
                    # Both BF16 boundaries are observable model semantics.
                    N.cast(total, out=packed)
                    N.copy(packed, Updated[row, destination, start : start + HALF])
                    N.cast(packed, out=value)
                    pre_value = N.load_scalar(pre[destination : destination + 1])
                    N.mul(value, pre_value, out=value)
                    if destination == 0:
                        N.copy(value, mixed)
                    else:
                        N.add(mixed, value, out=mixed)
                N.cast(mixed, out=collapsed[start : start + HALF])
                N.cast(collapsed[start : start + HALF], out=value)
                N.mul(value, value, out=work)
                N.reduce_sum(
                    work,
                    axis=0,
                    scratch=partial,
                    out=stat[part * 8 : part * 8 + 1],
                    order="r64_then_native_merge",
                )
            N.add(stat[:1], stat[8:9], out=stat[:1])
            N.mul(stat[:1], 1.0 / D, out=stat[:1])
            N.add(stat[:1], NORM_EPS, out=stat[:1])
            N.sqrt(stat[:1], out=stat[:1])
            N.fill(stat[8:9], 1.0)
            N.div(stat[8:9], stat[:1], out=stat[:1])
            inverse = N.load_scalar(stat[:1])
            for part in N.unroll(2):
                start = part * HALF
                N.cast(collapsed[start : start + HALF], out=value)
                N.mul(value, inverse, out=work)
                N.mul(work, weight[start : start + HALF], out=work)
                N.cast(work, out=packed)
                N.copy(packed, Out[row, start : start + HALF])
