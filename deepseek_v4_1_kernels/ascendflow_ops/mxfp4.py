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
        if mtiles > 1:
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
def decode_rank_ninner(packed, scales, buffers, constants, MICRO_K, WIDTH, INT4=False):
    absolute, decoded = buffers
    r = T.cast_packed(packed, out=decoded)
    if INT4:
        twice = r
    else:
        mask, threshold = constants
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
def load_ninner(P, S2, raw, scale, panel, n, k_offset, N, PANEL_K, ROWS, WIDTH, PACK_K):
    ratio = PACK_K // PANEL_K
    packed_panel = panel // ratio
    k_offset = k_offset + (panel % ratio) * PANEL_K
    begin = (packed_panel * (T.ceildiv(N, 16) * 16) + n) * (PACK_K // 8)
    begin_s = (packed_panel * (T.ceildiv(N, 16) * 16) + n) * (PACK_K // 32)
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
    p, scales, absolute, decoded, constants, ROWS, MICRO_K, WIDTH, K_PHASE, INT4=False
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
            INT4,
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
def vector_panel(inputs, buffers, constants, geometry, coordinates, INT4=False):
    P, S2, workspace = inputs
    raw, scale, absolute, decoded_pool = buffers
    PANEL_K, BN, MICRO_K, N, WORKSPACE_SLOTS, PACK_K = geometry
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
            PACK_K,
        )
    with T.Vector() as sid, T.Stage(1, name="decode"):
        phase = (sid * rows) % 32 if BN <= 128 else 0
        decode_ninner_panel(
            pv, sv, absolute, decoded, constants, rows, MICRO_K, width, phase, INT4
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
def gemm_panel(inputs, buffers, coordinates, geometry, UNIT_FLAG, INT4=False):
    A, P, S2, C, workspace = inputs
    a1, b1, a0, b0, c0, raw, scale, absolute, decoded, constants = buffers
    panel, row, col, group, valid_rows, first, generation = coordinates
    N, BM, BN, CK, kvalid, nvalid, panels, PANEL_K, MICRO_K, PACK_K = geometry
    workspace_slots = 1 if panels == 1 else 2
    vector_panel(
        (P, S2, workspace),
        (raw, scale, absolute, decoded),
        constants,
        (PANEL_K, BN, MICRO_K, N, workspace_slots, PACK_K),
        (panel, col, group, generation),
        INT4,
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
def compute_tiles(
    inputs,
    buffers,
    coordinates,
    geometry,
    UNIT_FLAG,
    INT4=False,
    INITIALIZE_CONSTANTS=False,
):
    worker, groups, begin, rows, group = coordinates
    K, N, BM, BN, CK, PANEL_K, MICRO_K, SWIZZLE, STREAM_TILES, PACK_K = geometry
    panels, ntiles = K // PANEL_K, N // BN
    mtiles = T.ceildiv(T.max(0, rows), BM)
    tiles = T.ceildiv(T.max(0, mtiles * ntiles - worker), groups)
    if ntiles % groups == 0:
        # Every worker receives the same complete number of N stripes. Keep
        # this count explicitly uniform instead of an equivalent core ceildiv.
        tiles = mtiles * (ntiles // groups)
    # The plain GEMM streams output tiles through one mixed pipeline. A grouped
    # invocation drains at each output tile, keeping its K extent constant.
    batches = 1 if STREAM_TILES else tiles
    steps = tiles * panels if STREAM_TILES else panels
    if tiles > 0:
        ready_buffers = buffers
        if INITIALIZE_CONSTANTS:
            a1, b1, a0, b0, c0, raw, scale, absolute, decoded, constants = buffers
            mask, threshold = constants
            with T.Vector():
                mv = T.fill(mask, 0x7FFF)
                tv = T.fill(threshold, 0x4400)
            ready_buffers = (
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
                    ready_buffers,
                    (
                        panel,
                        begin + mi * BM,
                        ni * BN,
                        group,
                        BM if UNIT_FLAG else T.min(BM, rows - mi * BM),
                        panel == 0,
                        generation,
                    ),
                    (N, BM, BN, CK, PANEL_K, BN, panels, PANEL_K, MICRO_K, PACK_K),
                    UNIT_FLAG,
                    INT4,
                )


@T.inline
def gemm_rows(
    inputs,
    buffers,
    coordinates,
    geometry,
    UNIT_FLAG,
    INT4=False,
    INITIALIZE_CONSTANTS=False,
):
    worker, groups, begin, rows, group = coordinates
    _K, _N, BM, _BN, _CK, _PANEL_K, _MICRO_K, _SWIZZLE, _STREAM_TILES, _PACK_K = (
        geometry
    )
    if _K <= _PANEL_K:
        # Single-panel projections need no unitflag retirement split.
        compute_tiles(
            inputs, buffers, coordinates, geometry, False, INT4, INITIALIZE_CONSTANTS
        )
    else:
        full = (rows // BM) * BM
        compute_tiles(
            inputs,
            buffers,
            (worker, groups, begin, full, group),
            geometry,
            UNIT_FLAG and _K > _PANEL_K,
            INT4,
            INITIALIZE_CONSTANTS,
        )
        if rows > full:
            compute_tiles(
                inputs,
                buffers,
                (
                    (worker + groups - ((full // BM) * (_N // _BN)) % groups) % groups,
                    groups,
                    begin + full,
                    rows - full,
                    group,
                ),
                geometry,
                False,
                INT4,
                INITIALIZE_CONSTANTS,
            )


@T.inline
def allocate_buffers(
    groups, K, N, BM, BN, CK, PANEL_K, MICRO_K, DECODE_SLOTS, INITIALIZE, INT4=False
):
    vk = PANEL_K // 2 if BN <= 128 else PANEL_K
    width = T.min(BN, 128)
    workspace_slots = 1 if INITIALIZE and K <= PANEL_K else 2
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
    if INT4:
        absolute = None
    else:
        shift = 128 // width
        absolute = T.alloc_ub((MICRO_K + 2 * shift, width), T.i16)[
            shift : MICRO_K + shift, :
        ]
    decoded = T.alloc_ub((vk, width), T.f16, slots=DECODE_SLOTS)
    if INT4:
        constants = ()
    else:
        mask = T.alloc_ub((MICRO_K + 2 * shift, width), T.i16)[
            shift : MICRO_K + shift, :
        ]
        threshold = T.alloc_ub((MICRO_K, width), T.i16)
        if INITIALIZE:
            with T.Vector():
                mv = T.fill(mask, 0x7FFF)
                tv = T.fill(threshold, 0x4400)
        else:
            mv, tv = mask, threshold
        constants = (mv, tv)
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
        constants,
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
        assert CK % 16 == 0, "whole Cube K chunks required"
        vk = PANEL_K // 2 if BN <= 128 else PANEL_K
        assert MICRO_K % 16 == 0 and vk % MICRO_K == 0, (
            "whole fractal decode microtiles required"
        )
        workspace, buffers = allocate_buffers(
            groups, K, N, BM, BN, CK, PANEL_K, MICRO_K, DECODE_SLOTS, False
        )
        gemm_rows(
            (A, P, S2, C, workspace),
            buffers,
            (group, groups, 0, M, group),
            (K, N, BM, BN, CK, PANEL_K, MICRO_K, 1, True, PANEL_K),
            UNIT_FLAG,
            False,
            True,
        )


@T.inline
def grouped_gemm(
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
    INT4=False,
):
    """One grouped schedule for MXFP4 ranks and actual signed INT4 values."""
    step_k = PANEL_K if STEP_K == 0 else STEP_K
    assert PANEL_K % step_k == 0 and K % step_k == 0, (
        "whole packed compute steps required"
    )
    groups = T.get_core_num("mixed")
    with T.Kernel(groups, kind="mixed") as group:
        if BM >= 128 and K > step_k:
            workspace, buffers = allocate_buffers(
                groups, K, N, BM, BN, CK, step_k, MICRO_K, DECODE_SLOTS, True, INT4
            )
            active = E
            if IS_METADATA:
                active = T.min(E, T.load_index(Routing[:1], minimum=0))
            begin = 0
            for visit in T.serial(active):
                if IS_METADATA:
                    offset = 4 + visit * 4
                    expert = T.load_index(
                        Routing[offset : offset + 1], minimum=0, maximum=E - 1
                    )
                    begin = T.load_index(
                        Routing[offset + 1 : offset + 2], minimum=0, maximum=capacity
                    )
                    rows = T.load_index(
                        Routing[offset + 2 : offset + 3],
                        minimum=0,
                        maximum=capacity - begin,
                    )
                    rows = T.max(0, rows)
                    end = begin + rows
                else:
                    expert = visit
                    end = T.load_index(
                        Routing[visit : visit + 1], minimum=0, maximum=capacity
                    )
                    rows = T.max(0, end - begin)
                worker = group
                if (N // BN) % groups != 0:
                    worker = (group + groups - (visit * (N // BN)) % groups) % groups
                gemm_rows(
                    (A, P[expert, :], S2[expert, :], C, workspace),
                    buffers,
                    (worker, groups, begin, rows, group),
                    (K, N, BM, BN, CK, step_k, MICRO_K, 8, K <= step_k, PANEL_K),
                    True,
                    INT4,
                )
                begin = end
        else:
            workspace, buffers = allocate_buffers(
                groups, K, N, BM, BN, CK, step_k, MICRO_K, DECODE_SLOTS, False, INT4
            )
            a1, b1, a0, b0, c0, raw, scale, absolute, decoded_pool, constants = buffers
            total = T.load_index(Routing[:1], minimum=0)
            tiles = T.ceildiv(T.max(0, total - group), groups)
            if tiles > 0:
                if INT4:
                    ready_constants = ()
                else:
                    mask, threshold = constants
                    with T.Vector():
                        mv = T.fill(mask, 0x7FFF)
                        tv = T.fill(threshold, 0x4400)
                    ready_constants = (mv, tv)
                panels = K // step_k
                workspace_slots = 2
                rows = step_k // 2 if BN <= 128 else step_k
                width = T.min(BN, 128)
                with T.Cube():
                    for slot in T.unroll(2):
                        T.copy(A[:BM, :step_k], a1.at(slot), valid_rows=1, pad_value=0)
                for generation in T.Dataflow(
                    tiles * panels,
                    issue_order={
                        "vector": ("load_codes", "publish", "decode"),
                        "cube": ("compute", "import"),
                    },
                ):
                    task = group + (generation // panels) * groups
                    desc = 4 + task * 4
                    panel = generation % panels
                    decoded = decoded_pool.at(generation)
                    with T.Vector() as sid, T.Stage(0, name="load_codes"):
                        label = T.load_index(
                            Routing[desc : desc + 1],
                            minimum=0,
                            maximum=E * (N // BN) - 1,
                        )
                        expert = label // (N // BN)
                        col = (label % (N // BN)) * BN
                        n = col if BN <= 128 else col + sid * 128
                        k_offset = sid * rows if BN <= 128 else 0
                        pv, sv = load_ninner(
                            P[expert, :],
                            S2[expert, :],
                            raw.at(generation),
                            scale.at(generation),
                            panel,
                            n,
                            k_offset,
                            N,
                            step_k,
                            rows,
                            width,
                            PANEL_K,
                        )
                    with T.Vector() as sid, T.Stage(1, name="decode"):
                        phase = (sid * rows) % 32 if BN <= 128 else 0
                        decode_ninner_panel(
                            pv,
                            sv,
                            absolute,
                            decoded,
                            ready_constants,
                            rows,
                            MICRO_K,
                            width,
                            phase,
                            INT4,
                        )
                    with T.Vector() as sid, T.Stage(2, name="publish"):
                        publish_panel(
                            decoded,
                            workspace,
                            generation,
                            group,
                            sid,
                            step_k,
                            BN,
                            workspace_slots,
                        )
                    with T.Cube(), T.Stage(0, name="import"):
                        coordinate = T.load_index(
                            Routing[desc + 1 : desc + 2], minimum=0
                        )
                        row = coordinate // (N // BN) // (BM + 1)
                        valid = (coordinate // (N // BN)) % (BM + 1)
                        av = T.copy(
                            A[row : row + BM, panel * step_k : (panel + 1) * step_k],
                            a1.at(generation),
                            valid_rows=valid,
                        )
                        with T.CopyGroup(name="b_panels"):
                            for kpart in T.unroll(T.ceildiv(step_k, 256)):
                                kb, ke = kpart * 256, T.min(step_k, (kpart + 1) * 256)
                                if BN <= 128:
                                    T.copy(
                                        workspace[
                                            group,
                                            generation % workspace_slots,
                                            kb:ke,
                                            :,
                                        ],
                                        b1.at(generation)[kb:ke, :],
                                    )
                                else:
                                    for part in T.unroll(2):
                                        T.copy(
                                            workspace[
                                                group,
                                                generation % workspace_slots,
                                                part,
                                                kb:ke,
                                                :,
                                            ],
                                            b1.at(generation)[
                                                kb:ke, part * 128 : (part + 1) * 128
                                            ],
                                        )
                        bv = b1.at(generation)
                    with T.Cube(), T.Stage(1, name="compute"):
                        coordinatec = T.load_index(
                            Routing[desc + 1 : desc + 2], minimum=0
                        )
                        rowc = coordinatec // (N // BN) // (BM + 1)
                        validc = (coordinatec // (N // BN)) % (BM + 1)
                        column = (coordinatec % (N // BN)) * BN
                        cube_panel(
                            (av, bv, C),
                            (a0, b0, c0),
                            (panel, rowc, column, validc, panel == 0),
                            (BM, CK, BN, panels, step_k),
                            False,
                        )


@jit(disjoint_external=True)
def mxfp4_grouped_gemm(
    A: T.Tensor((capacity, K), T.f16),
    P: T.Tensor((E, (K // PANEL_K) * N * (PANEL_K // 8)), T.i32),
    S2: T.Tensor((E, (K // PANEL_K) * N * (PANEL_K // 32)), T.f16),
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
    """One selected BM; full and partial rows share this single kernel entry."""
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
        False,
    )
