"""Plain and grouped MXFP4 GEMM with one decoder, layout and bounded panel pipeline.

The rank decoder and v2 payload originate from AscendFlow d594f0c.
This project owns both entry points and all device helpers.

Packing is independent of M tiles. With BN=256 the AIVs split N;
with BN=64/128 they split K and publish one contiguous matrix for the Cube.
All access ordering and panel retirement use the ordinary compiler path.
"""

from __future__ import annotations

from ascendflow import jit
from ascendflow import language as T

# ruff: noqa: F821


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
def decode_rank_ninner(packed, scales, buffers, constants, MICRO_K, WIDTH):
    absolute, decoded = buffers
    mask, threshold = constants
    r = T.cast_packed(packed, out=decoded)
    b = T.bitcast(r, T.i16)
    a = T.bitwise_and(b, mask, out=absolute)
    d = T.sub_relu(a, threshold, out=absolute)
    corrected = T.add(b, d, out=b)
    twice = T.bitcast(corrected, T.f16)
    for group in T.unroll(T.ceildiv(MICRO_K, 32)):
        T.mul(
            twice[group * 32 : T.min((group + 1) * 32, MICRO_K), :],
            scales[group * WIDTH : (group + 1) * WIDTH][None, :],
            out=decoded[group * 32 : T.min((group + 1) * 32, MICRO_K), :],
        )


@T.inline
def load_ninner(P, S2, raw, scale, panel, n, k_offset, N, PANEL_K, ROWS, WIDTH):
    begin = (panel * (T.ceildiv(N, 16) * 16) + n) * (PANEL_K // 8)
    begin_s = (panel * (T.ceildiv(N, 16) * 16) + n) * (PANEL_K // 32)
    begin = begin + k_offset * (WIDTH // 8)
    begin_s = begin_s + (k_offset // 32) * WIDTH
    p = T.copy(P[begin : begin + ROWS * WIDTH // 8], raw[: ROWS * WIDTH // 8])
    scales = T.copy(
        S2[begin_s : begin_s + T.ceildiv(ROWS, 32) * WIDTH],
        scale[: T.ceildiv(ROWS, 32) * WIDTH],
    )
    return p, scales


@T.inline
def decode_ninner_panel(
    p, scales, absolute, decoded, constants, ROWS, MICRO_K, WIDTH, K_PHASE
):
    for micro in T.serial(ROWS // MICRO_K):
        kk = micro * MICRO_K
        decode_rank_ninner(
            p[micro * (MICRO_K * WIDTH // 8) : (micro + 1) * (MICRO_K * WIDTH // 8)],
            scales[
                ((kk + K_PHASE) // 32) * WIDTH : ((kk + K_PHASE) // 32) * WIDTH
                + T.ceildiv(MICRO_K, 32) * WIDTH
            ],
            (absolute, decoded[kk : kk + MICRO_K, :]),
            constants,
            MICRO_K,
            WIDTH,
        )


@T.inline
def publish_panel(decoded, workspace, panel, group, sid, PANEL_K, BN, WORKSPACE_SLOTS):
    if BN <= 128:
        T.copy(
            decoded,
            workspace[
                group,
                panel % WORKSPACE_SLOTS,
                sid * (PANEL_K // 2) : (sid + 1) * (PANEL_K // 2),
                :,
            ],
        )
    else:
        T.copy(decoded, workspace[group, panel % WORKSPACE_SLOTS, sid, :, :])


@T.inline
def vector_panel(inputs, buffers, constants, geometry, coordinates):
    P, S2, workspace = inputs
    raw, scale, absolute, decoded_pool = buffers
    PANEL_K, BN, MICRO_K, N, WORKSPACE_SLOTS = geometry
    panel, col, group, generation = coordinates
    rows = PANEL_K // 2 if BN <= 128 else PANEL_K
    width = T.min(BN, 128)
    decoded = decoded_pool.at(generation)
    with T.Vector() as sid, T.Stage(0, name="load_codes"):
        n = col if BN <= 128 else col + sid * 128
        k_offset = sid * rows if BN <= 128 else 0
        pv, sv = load_ninner(
            P,
            S2,
            raw.at(generation),
            scale.at(generation),
            panel,
            n,
            k_offset,
            N,
            PANEL_K,
            rows,
            width,
        )
    with T.Vector() as sid, T.Stage(1, name="decode"):
        phase = (sid * rows) % 32 if BN <= 128 else 0
        decode_ninner_panel(
            pv, sv, absolute, decoded, constants, rows, MICRO_K, width, phase
        )
    with T.Vector() as sid, T.Stage(2, name="publish"):
        publish_panel(
            decoded, workspace, generation, group, sid, PANEL_K, BN, WORKSPACE_SLOTS
        )


@T.inline
def cube_panel(inputs, buffers, coordinates, geometry, UNIT_FLAG):
    av, bv, C = inputs
    a0, b0, c0 = buffers
    panel, row, col, valid_rows, first = coordinates
    BM, CK, nvalid, panels, PANEL_K = geometry
    # These native operations form one dispatch word. Rotating operand slots
    # overlap MTE1 and MAD without putting the final MAD in a child pipeline.
    for chunk in T.unroll(PANEL_K // CK):
        with T.CopyGroup(name="cube_operands"):
            aa = T.copy(av[:, chunk * CK : (chunk + 1) * CK], a0.at(chunk))
            bb = T.copy(bv[chunk * CK : (chunk + 1) * CK, :], b0.at(chunk))
        flag = 0
        if UNIT_FLAG:
            flag = (
                (3 if panel == panels - 1 else 2) if chunk == PANEL_K // CK - 1 else 2
            )
        T.matmul(
            aa, bb, accum=c0, initialize=first if chunk == 0 else False, unit_flag=flag
        )
    if panel == panels - 1:
        T.copy(
            c0[:, : T.ceildiv(nvalid, 16) * 16],
            C[row : row + BM, col : col + nvalid],
            valid_rows=None if UNIT_FLAG else valid_rows,
            unit_flag=3 if UNIT_FLAG else 0,
        )


@T.inline
def gemm_panel(inputs, buffers, coordinates, geometry, UNIT_FLAG):
    A, P, S2, C, workspace = inputs
    a1, b1, a0, b0, c0, raw, scale, absolute, decoded, constants = buffers
    panel, row, col, group, valid_rows, first, generation = coordinates
    N, BM, BN, CK, kvalid, nvalid, panels, PANEL_K, MICRO_K = geometry
    workspace_slots = 1 if panels == 1 else 2
    vector_panel(
        (P, S2, workspace),
        (raw, scale, absolute, decoded),
        constants,
        (PANEL_K, BN, MICRO_K, N, workspace_slots),
        (panel, col, group, generation),
    )
    with T.Cube(), T.Stage(0, name="import"):
        av = T.copy(
            A[row : row + BM, panel * PANEL_K : panel * PANEL_K + kvalid],
            a1.at(generation),
            valid_rows=valid_rows,
            pad_value=0,
        )
        with T.CopyGroup(name="b_panels"):
            # Native matrix DMA imports at most 256 rows per instruction.
            # Split the real K panel locally; GM and L1 dimensions stay exact.
            for kpart in T.unroll(T.ceildiv(PANEL_K, 256)):
                kb, ke = kpart * 256, T.min(PANEL_K, (kpart + 1) * 256)
                if BN <= 128:
                    T.copy(
                        workspace[group, generation % workspace_slots, kb:ke, :],
                        b1.at(generation)[kb:ke, :],
                    )
                else:
                    for part in T.unroll(2):
                        T.copy(
                            workspace[
                                group, generation % workspace_slots, part, kb:ke, :
                            ],
                            b1.at(generation)[kb:ke, part * 128 : (part + 1) * 128],
                        )
        bv = b1.at(generation)
    with T.Cube(), T.Stage(1, name="compute"):
        cube_panel(
            (av, bv, C),
            (a0, b0, c0),
            (panel, row, col, valid_rows, first),
            (BM, CK, nvalid, panels, PANEL_K),
            UNIT_FLAG and nvalid == BN,
        )


@T.inline
def compute_tiles(inputs, buffers, coordinates, geometry, UNIT_FLAG):
    worker, groups, begin, rows, group = coordinates
    K, N, BM, BN, CK, PANEL_K, MICRO_K, SWIZZLE, STREAM_TILES = geometry
    panels, ntiles = K // PANEL_K, N // BN
    mtiles = T.ceildiv(T.max(0, rows), BM)
    tiles = T.ceildiv(T.max(0, mtiles * ntiles - worker), groups)
    # The plain GEMM streams output tiles through one mixed pipeline. A grouped
    # invocation drains at each output tile, keeping its K extent constant.
    batches = 1 if STREAM_TILES else tiles
    steps = tiles * panels if STREAM_TILES else panels
    if tiles > 0:
        for batch in T.serial(batches):
            for generation in T.Dataflow(
                steps,
                issue_order={
                    "vector": ("load_codes", "publish", "decode"),
                    "cube": ("compute", "import"),
                },
            ):
                tile = generation // panels if STREAM_TILES else batch
                index = worker + tile * groups
                mi, ni = tile_coordinates(index, mtiles, ntiles, SWIZZLE)
                panel = generation % panels
                gemm_panel(
                    inputs,
                    buffers,
                    (
                        panel,
                        begin + mi * BM,
                        ni * BN,
                        group,
                        BM if UNIT_FLAG else T.min(BM, rows - mi * BM),
                        panel == 0,
                        generation,
                    ),
                    (N, BM, BN, CK, PANEL_K, BN, panels, PANEL_K, MICRO_K),
                    UNIT_FLAG,
                )


@T.inline
def gemm_rows(inputs, buffers, coordinates, geometry, UNIT_FLAG):
    worker, groups, begin, rows, group = coordinates
    _K, _N, BM, _BN, _CK, _PANEL_K, _MICRO_K, _SWIZZLE, _STREAM_TILES = geometry
    if _K <= _PANEL_K:
        # Single-panel projections need no unitflag retirement split.
        compute_tiles(inputs, buffers, coordinates, geometry, False)
    else:
        full = (rows // BM) * BM
        compute_tiles(
            inputs,
            buffers,
            (worker, groups, begin, full, group),
            geometry,
            UNIT_FLAG and _K > _PANEL_K,
        )
        if rows > full:
            compute_tiles(
                inputs,
                buffers,
                (worker, groups, begin + full, rows - full, group),
                geometry,
                False,
            )


@T.inline
def allocate_buffers(groups, K, N, BM, BN, CK, PANEL_K, MICRO_K, DECODE_SLOTS):
    vk = PANEL_K // 2 if BN <= 128 else PANEL_K
    width = T.min(BN, 128)
    workspace_slots = 1 if K <= PANEL_K else 2
    workspace = T.alloc_workspace(
        (groups, workspace_slots, PANEL_K, BN)
        if BN <= 128
        else (groups, workspace_slots, 2, PANEL_K, 128),
        T.f16,
    )
    a1 = T.alloc_l1((BM, PANEL_K), T.f16, slots=2)
    b1 = T.alloc_l1((PANEL_K, BN), T.f16, slots=2)
    a0 = T.alloc_l0a((BM, CK), T.f16, slots=2)
    b0 = T.alloc_l0b((CK, BN), T.f16, slots=2)
    c0 = T.alloc_l0c((BM, BN), T.f32)
    raw = T.alloc_ub((width * vk // 8,), T.i32, slots=2)
    scale = T.alloc_ub((width * T.ceildiv(vk, 32),), T.f16, slots=2)
    # Keep the two sources of And/SubRelu/Add in opposite 256-byte
    # halves of the 512-byte UB bank-group period. Two extra rows preserve
    # the phase of later allocations; only the middle rows are used.
    shift = 128 // width
    absolute = T.alloc_ub((MICRO_K + 2 * shift, width), T.i16)[
        shift : MICRO_K + shift, :
    ]
    decoded = T.alloc_ub((vk, width), T.f16, slots=DECODE_SLOTS)
    mask = T.alloc_ub((MICRO_K + 2 * shift, width), T.i16)[shift : MICRO_K + shift, :]
    threshold = T.alloc_ub((MICRO_K, width), T.i16)
    with T.Vector():
        mv = T.fill(mask, 0x7FFF)
        tv = T.fill(threshold, 0x4400)
    buffers = (
        a1,
        b1,
        a0,
        b0,
        c0,
        raw,
        scale,
        absolute,
        decoded,
        (mv, tv),
    )
    return workspace, buffers


@jit(disjoint_external=True)
def mxfp4_gemm(
    A: T.Tensor((M, K), T.f16),
    P: T.Tensor(
        (T.ceildiv(K, PANEL_K) * (T.ceildiv(N, 16) * 16) * (PANEL_K // 8),), T.i32
    ),
    S2: T.Tensor(
        (T.ceildiv(K, PANEL_K) * (T.ceildiv(N, 16) * 16) * (PANEL_K // 32),), T.f16
    ),
    C: T.Tensor((M, N), T.f16, access="write", write_disjoint=True, cache=OUTPUT_CACHE),
    M: T.i64,
    N: T.constexpr = 2304,
    K: T.constexpr = 5120,
    BM: T.constexpr = 128,
    BN: T.constexpr = 128,
    CK: T.constexpr = 64,
    GROUPS: T.constexpr = 0,
    OUTPUT_CACHE: T.constexpr = "normal",
    DECODE_SLOTS: T.constexpr = 1,
    PANEL_K: T.constexpr = 256,
    MICRO_K: T.constexpr = 64,
    UNIT_FLAG: T.constexpr = True,
):
    groups = T.get_core_num("mixed") if GROUPS == 0 else GROUPS
    with T.Kernel(groups, kind="mixed") as group:
        assert N > 0 and K > 0, "positive weight dimensions required"
        assert PANEL_K >= 32 and PANEL_K <= 512 and PANEL_K % 32 == 0, (
            "native group32 storage panels up to 512"
        )
        assert K % PANEL_K == 0 and N % BN == 0, (
            "native K/N must contain complete selected tiles"
        )
        assert BM % 16 == 0 and (BN == 64 or BN == 128 or BN == 256), (
            "whole Cube tiles with 64/128-column packed blocks required"
        )
        assert PANEL_K % CK == 0, "Cube chunks must divide the storage panel"
        vk = PANEL_K // 2 if BN <= 128 else PANEL_K
        assert MICRO_K % 16 == 0 and vk % MICRO_K == 0, (
            "whole fractal decode microtiles required"
        )
        workspace, buffers = allocate_buffers(
            groups, K, N, BM, BN, CK, PANEL_K, MICRO_K, DECODE_SLOTS
        )
        gemm_rows(
            (A, P, S2, C, workspace),
            buffers,
            (group, groups, 0, M, group),
            (K, N, BM, BN, CK, PANEL_K, MICRO_K, 1, True),
            UNIT_FLAG,
        )


@T.inline
def clear_tail(C, buffers, coordinates, geometry):
    a1, b1, a0, b0, c0 = buffers
    group, groups, begin, capacity = coordinates
    N, BM, BN, CK = geometry
    if begin < capacity:
        T.fill(a1.at(0), 0.0)
        T.fill(b1.at(0), 0.0)
        za = T.copy(a1.at(0)[:BM, :CK], a0.at(0))
        zb = T.copy(b1.at(0)[:CK, :BN], b0.at(0))
        ntiles = N // BN
        total = T.ceildiv(capacity - begin, BM) * ntiles
        for tile in T.serial(T.ceildiv(T.max(0, total - group), groups)):
            index = group + tile * groups
            row, column = begin + (index // ntiles) * BM, (index % ntiles) * BN
            T.matmul(za, zb, accum=c0, initialize=True)
            T.copy(
                c0,
                C[row : row + BM, column : column + BN],
                valid_rows=T.min(BM, capacity - row),
            )


@T.inline
def next_expert(GroupList, begin, first, total, E, SEARCH_STEPS):
    left, right, end = first, E - 1, total
    for search in T.serial(SEARCH_STEPS):
        if left < right:
            middle = T.min(E - 1, T.max(0, (left + right) // 2))
            boundary = T.load_index(GroupList[middle : middle + 1], minimum=0)
            if boundary <= begin:
                left = middle + 1
            else:
                right, end = middle, boundary
    expert = T.min(E - 1, T.max(0, left))
    return expert, end


@T.inline
def count_active_experts(GroupList, E, SEARCH_STEPS):
    active, previous = 0, 0
    if E <= 8:
        for candidate in T.serial(E):
            boundary = T.load_index(GroupList[candidate : candidate + 1], minimum=0)
            active = active + T.min(1, T.max(0, boundary - previous))
            previous = boundary
        total = previous
    else:
        total = T.load_index(GroupList[E - 1 : E], minimum=0)
        first = 0
        # This prepass contains only scalar control/immutable GM reads.
        # Once all rows are covered, the remaining iterations do no loads
        # and forward no mixed-pipeline notifications. In sparse decode,
        # scalar GM latency scales with active experts rather than E.
        for candidate in T.serial(E):
            if previous < total:
                expert, previous = next_expert(
                    GroupList, previous, first, total, E, SEARCH_STEPS
                )
                first = expert + 1
                active = active + 1
    return T.min(E, T.max(0, active)), total


@T.inline
def expert_at(GroupList, ordinal, total, E, SEARCH_STEPS):
    begin, first, expert, end = 0, 0, 0, 0
    for visit in T.serial(ordinal + 1):
        begin = end
        expert, end = next_expert(GroupList, begin, first, total, E, SEARCH_STEPS)
        first = expert + 1
    return expert, begin, end


@T.inline
def metadata_expert(Metadata, ordinal, E, capacity):
    offset = (T.min(E - 1, T.max(0, ordinal)) + 1) * 4
    expert = T.load_index(Metadata[offset : offset + 1], minimum=0, maximum=E - 1)
    begin = T.load_index(Metadata[offset + 1 : offset + 2], minimum=0, maximum=capacity)
    rows = T.load_index(
        Metadata[offset + 2 : offset + 3], minimum=0, maximum=capacity - begin
    )
    return expert, begin, T.max(0, rows)


@T.inline
def grouped_gemm_body(
    A,
    P,
    S2,
    Routing,
    C,
    capacity,
    E,
    N,
    K,
    BM,
    BN,
    CK,
    GROUPS,
    OUTPUT_CACHE,
    DECODE_SLOTS,
    PANEL_K,
    MICRO_K,
    SWIZZLE,
    SEARCH_STEPS,
    IS_METADATA,
):
    groups = T.get_core_num("mixed") if GROUPS == 0 else GROUPS
    with T.Kernel(groups, kind="mixed") as group:
        assert E > 0 and N > 0 and K > 0, (
            "positive local expert/matrix dimensions required"
        )
        assert N % BN == 0 and K % PANEL_K == 0, (
            "native K/N must contain complete selected tiles"
        )
        assert PANEL_K >= 32 and PANEL_K <= 512 and PANEL_K % 32 == 0, (
            "native group32 storage panels up to 512"
        )
        assert BM % 16 == 0 and (BN == 64 or BN == 128 or BN == 256), (
            "complete Cube/rank blocks required"
        )
        assert PANEL_K % CK == 0, "Cube chunks must divide storage panels"
        assert SWIZZLE > 0, "positive tile window required"
        vk = PANEL_K // 2 if BN <= 128 else PANEL_K
        assert MICRO_K % 16 == 0 and vk % MICRO_K == 0, (
            "whole fractal decode microtiles required"
        )
        workspace, buffers = allocate_buffers(
            groups, K, N, BM, BN, CK, PANEL_K, MICRO_K, DECODE_SLOTS
        )
        if IS_METADATA:
            active = T.min(E, T.load_index(Routing[0:1], minimum=0))
            total = T.load_index(Routing[1:2], minimum=0)
        else:
            active, total = count_active_experts(Routing, E, SEARCH_STEPS)
        if (BM < 128 or K <= PANEL_K) and active > 0 and active <= groups:
            # Each core subset streams one expert, with all metadata resolved
            # before entering the output/K pipeline.
            ordinal = (group * active) // groups
            first_group = T.ceildiv(ordinal * groups, active)
            last_group = T.ceildiv((ordinal + 1) * groups, active)
            if IS_METADATA:
                expert, begin, expert_rows = metadata_expert(
                    Routing, ordinal, E, capacity
                )
            else:
                expert, begin, end = expert_at(Routing, ordinal, total, E, SEARCH_STEPS)
                expert_rows = end - begin
            gemm_rows(
                (A, P[expert, :], S2[expert, :], C, workspace),
                buffers,
                (
                    group - first_group,
                    last_group - first_group,
                    begin,
                    expert_rows,
                    group,
                ),
                (K, N, BM, BN, CK, PANEL_K, MICRO_K, SWIZZLE, True),
                K > 2 * PANEL_K,
            )
        else:
            if E > groups or BM >= 128:
                begin, first = 0, 0
                for visit in T.serial(active):
                    if IS_METADATA:
                        expert, begin, expert_rows = metadata_expert(
                            Routing, visit, E, capacity
                        )
                        end = begin + expert_rows
                    else:
                        expert, end = next_expert(
                            Routing, begin, first, total, E, SEARCH_STEPS
                        )
                        expert_rows = T.max(0, end - begin)
                    worker = group
                    if (N // BN) % groups != 0:
                        worker = (
                            group + groups - (visit * (N // BN)) % groups
                        ) % groups
                    gemm_rows(
                        (A, P[expert, :], S2[expert, :], C, workspace),
                        buffers,
                        (worker, groups, begin, expert_rows, group),
                        (K, N, BM, BN, CK, PANEL_K, MICRO_K, SWIZZLE, False),
                        True,
                    )
                    begin = end
                    first = expert + 1
        with T.Cube():
            clear_tail(
                C, buffers[:5], (group, groups, total, capacity), (N, BM, BN, CK)
            )


@jit(disjoint_external=True)
def mxfp4_grouped_gemm(
    A: T.Tensor((capacity, K), T.f16),
    P: T.Tensor((E, T.ceildiv(K, PANEL_K) * N * (PANEL_K // 8)), T.i32),
    S2: T.Tensor((E, T.ceildiv(K, PANEL_K) * N * (PANEL_K // 32)), T.f16),
    GroupList: T.Tensor((E,), T.i64),
    C: T.Tensor(
        (capacity, N), T.f16, access="write", write_disjoint=True, cache=OUTPUT_CACHE
    ),
    capacity: T.i64,
    E: T.constexpr = 48,
    N: T.constexpr = 4608,
    K: T.constexpr = 5120,
    BM: T.constexpr = 32,
    BN: T.constexpr = 256,
    CK: T.constexpr = 64,
    GROUPS: T.constexpr = 20,
    OUTPUT_CACHE: T.constexpr = "normal",
    DECODE_SLOTS: T.constexpr = 1,
    PANEL_K: T.constexpr = 256,
    MICRO_K: T.constexpr = 64,
    SWIZZLE: T.constexpr = 1,
    SEARCH_STEPS: T.constexpr = 9,
):
    grouped_gemm_body(
        A,
        P,
        S2,
        GroupList,
        C,
        capacity,
        E,
        N,
        K,
        BM,
        BN,
        CK,
        GROUPS,
        OUTPUT_CACHE,
        DECODE_SLOTS,
        PANEL_K,
        MICRO_K,
        SWIZZLE,
        SEARCH_STEPS,
        False,
    )


@jit(disjoint_external=True)
def mxfp4_grouped_gemm_metadata(
    A: T.Tensor((capacity, K), T.f16),
    P: T.Tensor((E, T.ceildiv(K, PANEL_K) * N * (PANEL_K // 8)), T.i32),
    S2: T.Tensor((E, T.ceildiv(K, PANEL_K) * N * (PANEL_K // 32)), T.f16),
    Metadata: T.Tensor((4 * (E + 1),), T.i64),
    C: T.Tensor(
        (capacity, N), T.f16, access="write", write_disjoint=True, cache=OUTPUT_CACHE
    ),
    capacity: T.i64,
    E: T.constexpr = 48,
    N: T.constexpr = 4608,
    K: T.constexpr = 5120,
    BM: T.constexpr = 32,
    BN: T.constexpr = 256,
    CK: T.constexpr = 64,
    GROUPS: T.constexpr = 20,
    OUTPUT_CACHE: T.constexpr = "normal",
    DECODE_SLOTS: T.constexpr = 1,
    PANEL_K: T.constexpr = 256,
    MICRO_K: T.constexpr = 64,
    SWIZZLE: T.constexpr = 1,
    SEARCH_STEPS: T.constexpr = 9,
):
    grouped_gemm_body(
        A,
        P,
        S2,
        Metadata,
        C,
        capacity,
        E,
        N,
        K,
        BM,
        BN,
        CK,
        GROUPS,
        OUTPUT_CACHE,
        DECODE_SLOTS,
        PANEL_K,
        MICRO_K,
        SWIZZLE,
        SEARCH_STEPS,
        True,
    )
