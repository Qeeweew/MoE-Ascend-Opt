// Included once per native geometry namespace. The launch owns configuration.
constexpr int K = GMM_K, N = GMM_N, BM = GMM_BM, BN = GMM_BN;
constexpr int PK = GMM_PK, SK = GMM_SK, CK = GMM_CK, MK = GMM_MK;
constexpr int Width = GMM_PN, Parts = BN / Width;
constexpr bool SplitN = Parts % 2 == 0;
constexpr int LocalParts = SplitN ? Parts / 2 : Parts;
constexpr int Rows = SplitN ? SK : SK / 2;
constexpr bool JoinDecode = Rows % 32 == 0;
constexpr int DecodeRows = JoinDecode ? LocalParts * Rows : Rows;
constexpr int DecodeParts = JoinDecode ? 1 : LocalParts;
constexpr int Panels = K / SK, Ntiles = N / BN;
constexpr bool CompactM = BM * BN == 32768 || BM == 128;
// Compact sub-128-KiB accumulators retire FIX before reconfiguring/importing
// the next operand packet. Full 128-KiB geometry retains unit-flag overlap.
constexpr bool FixBeforeImport = BM * BN <= 1024 || (BM == 128 && BM * BN < 32768);
constexpr int CodePartBytes = Rows * Width / 2;
constexpr int ScalePartBytes = ((Rows + 31) / 32) * Width * 2;
constexpr int DecPartBytes = Rows * Width * 2;
constexpr int CodeBytes = LocalParts * CodePartBytes;
constexpr int ScaleBytes = LocalParts * ScalePartBytes;
constexpr int DecBytes = LocalParts * DecPartBytes;
constexpr int MicroBytes = MK * Width * 2;
constexpr int ABytes = BM * SK * 2, BBytes = SK * BN * 2;
constexpr int A0Bytes = BM * CK * 2, B0Bytes = CK * BN * 2;
constexpr int DecodeSlots = 2 * CodeBytes + 2 * ScaleBytes + 2 * DecBytes + MicroBytes + 1536 <= 196608 ? 2 : 1;
static_assert(K % SK == 0 && (PK % SK == 0 || (SK == 2 * PK && !SplitN)) && N % BN == 0);
static_assert(BN % Width == 0);
static_assert(DecodeRows % MK == 0 && MK % 16 == 0 && MK * Width / 128 <= 255);
static_assert(MK == 16 || MK % 32 == 0, "decode microtiles must not straddle scale groups");
static_assert(BM * BN * 4 <= 131072 && 2 * (ABytes + BBytes) <= 524288);
static_assert(A0Bytes * 2 <= 65536 && B0Bytes * 2 <= 65536);

struct Tile { int64_t expert, row, col; int valid; };

// Monotone cursor: each actor visits the compact expert table only once.
// A global cyclic task assignment carries N-stripe imbalance across experts.
template<int Metadata>
struct Schedule {
    __gm__ volatile int64_t *routing;
    int experts, visit = 0;
    int64_t capacity, total = 0, prefix = 0, begin = 0, end = 0, expert = 0, tasks = 0;
    __aicore__ Schedule(__gm__ uint8_t *p, int e, int64_t cap)
        : routing((__gm__ volatile int64_t *)p), experts(e), capacity(cap) {
        if constexpr (Metadata) experts = int(routing[0]) < e ? int(routing[0]) : e;
        else total = routing[e - 1];
    }
    // A cursor already on the final nonempty expert knows the exact local
    // extent. This needs no extra route reads or all-expert preprocessing.
    __aicore__ inline int64_t known_steps(int core, int cores) const {
        if (visit < experts && (Metadata || end < total)) return -1;
        return (prefix + tasks - core + cores - 1) / cores * Panels;
    }
    __aicore__ __attribute__((always_inline)) inline bool next(int64_t index, Tile &t) {
        while (index >= prefix + tasks) {
            prefix += tasks;
            // Monotone GroupList cannot contain more nonempty experts once
            // its final row has been reached. Skip the empty suffix in O(1).
            if (!Metadata && end >= total) return false;
            if (visit >= experts) return false;
            if constexpr (Metadata) {
                int64_t offset = 4 + int64_t(visit) * 4;
                expert = routing[offset];
                begin = routing[offset + 1];
                end = begin + routing[offset + 2];
            } else {
                // A monotone GroupList can locate a long empty run without
                // reading every missing expert on all three actors. Gallop
                // first, then lower_bound inside that interval; dense and
                // single-gap routes retain their one-load-per-entry path.
                int64_t value = routing[visit];
                if (value == end) {
                    int64_t origin = visit, lo = origin + 1, hi, distance = 1;
                    do {
                        hi = origin + distance < experts ? origin + distance : experts - 1;
                        value = hi == experts - 1 ? total : routing[hi];
                        if (value > end) break;
                        lo = hi + 1;
                        distance *= 2;
                    } while (true);
                    while (lo < hi) {
                        int64_t mid = (lo + hi) / 2;
                        int64_t boundary = routing[mid];
                        if (boundary > end) { hi = mid; value = boundary; }
                        else lo = mid + 1;
                    }
                    visit = int(lo);
                }
                expert = visit;
                begin = end;
                end = value;
            }
            ++visit;
            // Public contract requires valid sorted, disjoint ranges.
            int64_t count = end > begin ? end - begin : 0;
            tasks = ((count + BM - 1) / BM) * Ntiles;
        }
        int64_t local = index - prefix;
        int64_t mi = local / Ntiles, ni = local % Ntiles;
        if constexpr (BM >= 128) {
            int64_t mtiles = tasks / Ntiles;
            if (mtiles > 1) {
                int64_t mbase = (local / (8 * Ntiles)) * 8;
                int64_t height = mtiles - mbase < 8 ? mtiles - mbase : 8;
                int64_t relative = local % (8 * Ntiles);
                int64_t nbase = (relative / (height * 8)) * 8;
                int64_t width = Ntiles - nbase < 8 ? Ntiles - nbase : 8;
                int64_t inner = relative % (height * 8);
                mi = mbase + inner % height;
                ni = nbase + (inner / height + inner % height) % width;
            }
        }
        t.expert = expert;
        t.row = begin + mi * BM;
        t.col = ni * BN;
        t.valid = int(end - t.row < BM ? end - t.row : BM);
        return true;
    }
};

template<pipe_t Pipe>
__aicore__ inline void block_wait(int slot, bool released) {
    // Arch22 event IDs must be compile-time operands.
    if (released) {
        if (slot == 0) asc_sync_block_wait(Pipe, uint16_t(2));
        else asc_sync_block_wait(Pipe, uint16_t(3));
    } else {
        if (slot == 0) asc_sync_block_wait(Pipe, uint16_t(0));
        else asc_sync_block_wait(Pipe, uint16_t(1));
    }
}
template<pipe_t Pipe>
__aicore__ inline void block_arrive(int slot, bool released) {
    if (released) {
        if (slot == 0) asc_sync_block_arrive(Pipe, uint16_t(2));
        else asc_sync_block_arrive(Pipe, uint16_t(3));
    } else {
        if (slot == 0) asc_sync_block_arrive(Pipe, uint16_t(0));
        else asc_sync_block_arrive(Pipe, uint16_t(1));
    }
}

#include "streaming.h"

template<bool Int4, int Metadata>
__aicore__ __attribute__((always_inline)) inline void vector_run(__gm__ uint8_t *packed, __gm__ uint8_t *scales,
                         __gm__ uint8_t *routing, __gm__ uint8_t *workspace,
                         int experts, int metadata, int64_t capacity, int cores) {
    constexpr int MK = Int4 ? GMM_MK : GMM_MX_MK;
    constexpr int MicroBytes = MK * Width * 2;
    constexpr int BufferedSlots = 2 * CodeBytes + 2 * ScaleBytes + 2 * DecBytes
        + (Int4 ? 1 : 3) * MicroBytes + 1536 <= 196608 ? 2 : 1;
    constexpr int DecodeSlots = BM >= 128 && Parts == 1 && Panels > 1 ? 1 : BufferedSlots;
    if constexpr (BufferedSlots == 1 && Panels > 1 && JoinDecode && MK <= Rows && Rows % MK == 0
        && 2 * CodeBytes + 2 * ScaleBytes + (Int4 ? 3 : 5) * MicroBytes + 1536 <= 196608) {
        vector_streaming<Int4, Metadata>(packed, scales, routing, workspace, experts, metadata, capacity, cores);
        return;
    }
    constexpr int Raw = 0, Scale = 2 * CodeBytes;
    constexpr int Absolute = Scale + 2 * ScaleBytes + 256;
    constexpr int Decoded = Int4 ? Scale + 2 * ScaleBytes : Absolute + MicroBytes + 256;
    constexpr int Mask = Decoded + DecodeSlots * DecBytes + 256;
    constexpr int Threshold = Mask + MicroBytes + 256;
    static_assert((Int4 ? Mask : Threshold + MicroBytes) <= 196608, "UB budget exceeded");
    auto raw = (__ubuf__ uint8_t *)Raw;
    auto scale = (__ubuf__ uint8_t *)Scale;
    auto absolute = (__ubuf__ int16_t *)Absolute;
    auto decoded = (__ubuf__ uint8_t *)Decoded;
    auto mask = (__ubuf__ int16_t *)Mask;
    auto threshold = (__ubuf__ int16_t *)Threshold;
    int core = asc_get_block_idx(), sid = asc_get_sub_block_id();
    if constexpr (!Int4) {
        asc_duplicate(mask, int16_t(0x7fff), uint32_t(MK * Width));
        asc_duplicate(threshold, int16_t(0x4400), uint32_t(MK * Width));
        asc_sync_pipe(PIPE_V);
    }
    Schedule<Metadata> schedule(routing, experts, capacity);
    Tile tile{};
    if (!schedule.next(core, tile)) return;
    // Explicit three-stage issue order: load(t), publish(t-2), decode(t-1).
    const int64_t known = schedule.known_steps(core, cores);
    int64_t count = known;
    for (int64_t step = 0; count < 0 || step < count + 2; ++step) {
        if (count < 0 || step < count) {
            int panel = step % Panels;
            if (panel == 0 && !schedule.next(core + (step / Panels) * cores, tile)) {
                count = step;
            } else {
                int slot = step & 1;
                if (step >= 2) {
                    asc_sync_wait(PIPE_V, PIPE_MTE2, event_t(slot));
                }
                int64_t col = tile.col + (SplitN ? sid * LocalParts * Width : 0);
                int koff, packed_panel;
                if constexpr (SK > PK) {
                    // Each AIV consumes one complete storage panel. Cube joins
                    // their K halves, avoiding a format change or extra GM reads.
                    koff = 0;
                    packed_panel = panel * 2 + sid;
                } else {
                    koff = (panel % (PK / SK)) * SK + (SplitN ? 0 : sid * Rows);
                    packed_panel = panel / (PK / SK);
                }
                int64_t base = int64_t(packed_panel) * N + col;
                int64_t poff = tile.expert * (int64_t(K) * N / 2) + base * (PK / 2) + koff * Width / 2;
                int64_t soff = tile.expert * (int64_t(K) * N / 16) + base * (PK / 16) + (koff / 32) * Width * 2;
                if constexpr (LocalParts == 1 || PK * Width / 2 == CodePartBytes)
                    asc_copy_gm2ub(raw + slot * CodeBytes, packed + poff, uint32_t(CodeBytes));
                else asc_copy_gm2ub(raw + slot * CodeBytes, packed + poff,
                    uint16_t(LocalParts), uint16_t(CodePartBytes / 32),
                    uint16_t((PK * Width / 2 - CodePartBytes) / 32), uint16_t(0));
                asc_sync_notify(PIPE_MTE2, PIPE_V, event_t(slot));
                if (step >= 2) asc_sync_wait(PIPE_V, PIPE_MTE2, event_t(slot + 2));
                if constexpr (LocalParts == 1 || PK * Width / 16 == ScalePartBytes)
                    asc_copy_gm2ub(scale + slot * ScaleBytes, scales + soff, uint32_t(ScaleBytes));
                else asc_copy_gm2ub(scale + slot * ScaleBytes, scales + soff,
                    uint16_t(LocalParts), uint16_t(ScalePartBytes / 32),
                    uint16_t((PK * Width / 16 - ScalePartBytes) / 32), uint16_t(0));
                asc_sync_notify(PIPE_MTE2, PIPE_V, event_t(slot + 2));
            }
        }
        if (step >= 2) {
            int64_t g = step - 2;
            int slot = g & 1;
            if (g >= 2) block_wait<PIPE_MTE3>( slot, true);
            int ds = DecodeSlots == 2 ? slot : 0;
            asc_sync_wait(PIPE_V, PIPE_MTE3, event_t(ds));
            int64_t off = int64_t(core) * (2 * BBytes) + slot * BBytes
                + (SplitN ? sid * DecBytes : sid * DecPartBytes);
            if constexpr (LocalParts == 1 || SK * Width * 2 == DecPartBytes)
                asc_copy_ub2gm(workspace + off, decoded + ds * DecBytes, uint32_t(DecBytes));
            else asc_copy_ub2gm(workspace + off, decoded + ds * DecBytes,
                uint16_t(LocalParts), uint16_t(DecPartBytes / 32), uint16_t(0),
                uint16_t((SK * Width * 2 - DecPartBytes) / 32));
            block_arrive<PIPE_MTE3>( slot, false);
            if (count < 0 || g + DecodeSlots < count) asc_sync_notify(PIPE_MTE3, PIPE_V, event_t(ds));
        }
        int64_t g = step - 1;
        if (step >= 1 && (count < 0 || g < count)) {
            int slot = g & 1;
            int ds = DecodeSlots == 2 ? slot : 0;
            if (g >= DecodeSlots) asc_sync_wait(PIPE_MTE3, PIPE_V, event_t(ds));
            asc_sync_wait(PIPE_MTE2, PIPE_V, event_t(slot));
            auto dest = (__ubuf__ half *)(decoded + ds * DecBytes);
            auto ss = (__ubuf__ half *)(scale + slot * ScaleBytes);
            for (int part = 0; part < DecodeParts; ++part) {
              for (int micro = 0; micro < DecodeRows / MK; ++micro) {
                auto d = dest + part * DecodeRows * Width + micro * MK * Width;
                // The next cast writes a disjoint microtile and can overlap
                // the preceding multiply. The following barrier protects the
                // shared correction scratch before the next And/SubRelu/Add.
                asc_int42half(d, (__ubuf__ int4b_t *)(raw + slot * CodeBytes + part * DecodeRows * Width / 2 + micro * MK * Width / 2), uint32_t(MK * Width));
                if (part == DecodeParts - 1 && micro == DecodeRows / MK - 1
                    && (known < 0 || g + 2 < known)) asc_sync_notify(PIPE_V, PIPE_MTE2, event_t(slot));
                if constexpr (!Int4) {
                    asc_sync_pipe(PIPE_V);
                    asc_set_mask_norm();
                    asc_set_vector_mask(~uint64_t(0), ~uint64_t(0));
                    // Expanded constants retain the opposite 256-byte bank
                    // phase on every repeat; stride-zero broadcasts conflict
                    // with every second repeat of the correction scratch.
                    asc_and(absolute, (__ubuf__ int16_t *)d, mask, uint8_t(MK * Width / 128), 1, 1, 1, 8, 8, 8);
                    asc_sync_pipe(PIPE_V);
                    asc_sub_relu(absolute, absolute, threshold, uint8_t(MK * Width / 128), 1, 1, 1, 8, 8, 8);
                    asc_sync_pipe(PIPE_V);
                    asc_add((__ubuf__ int16_t *)d, (__ubuf__ int16_t *)d, absolute, uint32_t(MK * Width));
                }
                if (part == 0 && micro == 0) asc_sync_wait(PIPE_MTE2, PIPE_V, event_t(slot + 2));
                asc_sync_pipe(PIPE_V);
                asc_set_mask_norm();
                asc_set_vector_mask(uint64_t(Width == 128 ? ~uint64_t(0) : 0), ~uint64_t(0));
                #pragma unroll
                for (int kk = 0; kk < MK; kk += 32) {
                    constexpr int Repeats = MK < 32 ? MK : 32;
                    int phase = SplitN ? 0 : (sid * Rows) % 32;
                    auto s = ss + part * (ScalePartBytes / 2) + ((micro * MK + kk + phase) / 32) * Width;
                    asc_mul(d + kk * Width, d + kk * Width, s, uint8_t(Repeats), 1, 1, 1, Width / 16, Width / 16, 0);
                }
              }
            }
            if (known < 0 || g + 2 < known) asc_sync_notify(PIPE_V, PIPE_MTE2, event_t(slot + 2));
            asc_sync_notify(PIPE_V, PIPE_MTE3, event_t(ds));
        }
    }
    // Consume the final local ring credits. Cross-core credits are also drained.
    for (int slot = 0; slot < 2; ++slot) {
        if (count > slot) {
            if (known < 0) {
                asc_sync_wait(PIPE_V, PIPE_MTE2, event_t(slot));
                asc_sync_wait(PIPE_V, PIPE_MTE2, event_t(slot + 2));
            }
            if (known < 0) block_wait<PIPE_MTE3>(slot, true);
        }
    }
    asc_sync_notify(PIPE_MTE3, PIPE_S, event_t(7));
    asc_sync_wait(PIPE_MTE3, PIPE_S, event_t(7));
}

// Separate complete/tail operand packets, as in AscendFlow's gemm_rows.
// Complete tiles keep MAD/load3d dimensions and unit flags compile-time
// constants without scanning the device routes or duplicating the scheduler.
template<bool Full>
__aicore__ __attribute__((always_inline)) inline void cube_compute(__gm__ uint8_t *c, const Tile &current,
    int64_t g, int64_t known, int &last_matrix_m, bool &previous_unit) {
    auto a1 = (__cbuf__ uint8_t *)0;
    auto b1 = (__cbuf__ uint8_t *)(2 * ABytes);
    auto a0 = (__ca__ uint8_t *)0;
    auto b0 = (__cb__ uint8_t *)0;
    int slot = g & 1, panel = g % Panels;
    auto c0 = (__cc__ float *)0;
    int matrix_m = Full || !CompactM ? BM : (current.valid + 15) & ~15;
    // Match AscendFlow: complete large-M tiles use hardware L0C
    // retirement, including geometries that use less than 128 KiB.
    // Partial tiles retain explicit retirement and fixed-M import
    // unless their geometry supports compact operands below.
    constexpr bool unit = Full && BM >= 128 && Panels > 1 && !FixBeforeImport;
    if constexpr (FixBeforeImport) {
        if (panel == 0 && g > 0) asc_sync_wait(PIPE_FIX, PIPE_MTE1, event_t(5));
    }
    if (panel == 0 && matrix_m > 16 && matrix_m != last_matrix_m) {
        asc_sync_notify(PIPE_MTE1, PIPE_S, event_t(6));
        asc_sync_wait(PIPE_MTE1, PIPE_S, event_t(6));
        asc_l13d_fmatrix_config cfg = { .config = uint64_t(matrix_m) | (uint64_t(1) << 16) };
        asc_set_l13d_fmatrix(cfg);
        asc_sync_notify(PIPE_S, PIPE_MTE1, event_t(6));
        asc_sync_wait(PIPE_S, PIPE_MTE1, event_t(6));
        last_matrix_m = matrix_m;
    }
    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, event_t(slot));
    #pragma unroll
    for (int chunk = 0; chunk < SK / CK; ++chunk) {
        int os = (g * (SK / CK) + chunk) & 1;
        if (g * (SK / CK) + chunk >= 2) asc_sync_wait(PIPE_M, PIPE_MTE1, event_t(os));
        // L1 A is [K/16, BM, 16]; L0A is [BM/16, CK/16,16,16].
        if (matrix_m == 16) {
            asc_copy_l12l0a((__ca__ half *)(a0 + os * A0Bytes),
                (__cbuf__ half *)(a1 + slot * ABytes + chunk * CK * 32), 0, CK / 16, 1, 0);
        } else {
            asc_copy_l12l0a((__ca__ half *)(a0 + os * A0Bytes),
                (__cbuf__ half *)(a1 + slot * ABytes + chunk * CK * matrix_m * 2),
                CK, matrix_m, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, false, false, CK);
        }
        if (chunk == SK / CK - 1 && (known < 0 || g + 2 < known))
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, event_t(slot));
        if (chunk == 0) asc_sync_wait(PIPE_MTE2, PIPE_MTE1, event_t(slot + 2));
        asc_copy_l12l0b((__cb__ half *)(b0 + os * B0Bytes),
            (__cbuf__ half *)(b1 + slot * BBytes + chunk * CK * 32),
            BN, CK, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, false, true, BN);
        if (chunk == SK / CK - 1 && (known < 0 || g + 2 < known))
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, event_t(slot + 2));
        asc_sync_notify(PIPE_MTE1, PIPE_M, event_t(os));
        if (panel == 0 && chunk == 0 && g > 0) {
            if (!previous_unit) asc_sync_wait(PIPE_FIX, PIPE_M, event_t(0));
            else if (!unit) {
                // Retire the unit-flag epoch before changing the L0C
                // footprint. FIX->M alone does not drain that epoch.
                asc_sync_notify(PIPE_M, PIPE_S, event_t(6));
                asc_sync_wait(PIPE_M, PIPE_S, event_t(6));
                asc_sync_notify(PIPE_FIX, PIPE_S, event_t(6));
                asc_sync_wait(PIPE_FIX, PIPE_S, event_t(6));
                asc_sync_notify(PIPE_S, PIPE_M, event_t(6));
                asc_sync_wait(PIPE_S, PIPE_M, event_t(6));
            }
        }
        asc_sync_wait(PIPE_MTE1, PIPE_M, event_t(os));
        int flag = unit ? (panel == Panels - 1 && chunk == SK / CK - 1 ? 3 : 2) : 0;
        asc_mmad(c0, (__ca__ half *)(a0 + os * A0Bytes), (__cb__ half *)(b0 + os * B0Bytes),
            matrix_m, CK, BN, flag, false, false, panel == 0 && chunk == 0);
        asc_sync_notify(PIPE_M, PIPE_MTE1, event_t(os));
    }
    if (panel == Panels - 1) {
        if (!unit) {
            asc_sync_notify(PIPE_M, PIPE_FIX, event_t(0));
            asc_sync_wait(PIPE_M, PIPE_FIX, event_t(0));
        }
        asc_copy_l0c2gm((__gm__ half *)(c + (current.row * N + current.col) * 2), c0,
            BN, Full ? BM : current.valid, N, matrix_m, unit ? 3 : 0, uint64_t(QuantMode_t::F322F16), 0, false, true);
        if (!unit) asc_sync_notify(PIPE_FIX, PIPE_M, event_t(0));
        if constexpr (FixBeforeImport) {
            // Keep scalar routing/prefetch independent of FIX retirement.
            asc_sync_notify(PIPE_FIX, PIPE_MTE1, event_t(5));
        }
        previous_unit = unit;
    }
}

template<int Metadata>
__aicore__ __attribute__((always_inline)) inline void cube_run(__gm__ uint8_t *a, __gm__ uint8_t *routing,
                       __gm__ uint8_t *c, __gm__ uint8_t *workspace,
                       int experts, int metadata, int64_t capacity, int cores) {
    auto a1 = (__cbuf__ uint8_t *)0;
    auto b1 = (__cbuf__ uint8_t *)(2 * ABytes);
    int core = asc_get_block_idx();
    asc_set_l0c_copy_params(1, 0, 0);
    asc_sync_notify(PIPE_S, PIPE_FIX, event_t(0));
    asc_sync_wait(PIPE_S, PIPE_FIX, event_t(0));
    { asc_load3d_v2_config cfg = { .config = uint64_t(1) << 16 };
      asc_set_l13d_rpt(cfg); asc_set_l13d_padding(uint64_t(0)); asc_set_l13d_size(uint64_t(0)); }
    { asc_l13d_fmatrix_config cfg = { .config = uint64_t(BM) | (uint64_t(1) << 16) };
      asc_set_l13d_fmatrix(cfg); }
    { asc_l13d_fmatrix_config cfg = { .config = uint64_t(SK) | (uint64_t(1) << 16) };
      asc_set_l13d_fmatrix_b(cfg); }
    // Configure operand import independently of the first activation DMA.
    // Each L1 slot initializes its inactive lanes only on its first partial use.
    asc_sync_notify(PIPE_S, PIPE_MTE1, event_t(6));
    asc_sync_wait(PIPE_S, PIPE_MTE1, event_t(6));
    Schedule<Metadata> schedule(routing, experts, capacity);
    Tile next{}, current{};
    if (!schedule.next(core, next)) return;
    const int64_t known = schedule.known_steps(core, cores);
    int64_t count = known;
    int64_t madds = 0;
    int initialized0 = 0, initialized1 = 0;
    int last_matrix_m = BM;
    bool previous_unit = false;
    for (int64_t step = 0; count < 0 || step < count + 1; ++step) {
        int64_t g = step - 1;
        if (step >= 1) {
            if constexpr (BM >= 128) {
                if (current.valid == BM) cube_compute<true>(c, current, g, known, last_matrix_m, previous_unit);
                else cube_compute<false>(c, current, g, known, last_matrix_m, previous_unit);
            } else cube_compute<false>(c, current, g, known, last_matrix_m, previous_unit);
            madds += SK / CK;
        }

        if (count < 0 || step < count) {
            int panel = step % Panels;
            if (panel == 0 && !schedule.next(core + (step / Panels) * cores, next)) {
                count = step;
            } else {
                int slot = step & 1;
                if (step >= 2) asc_sync_wait(PIPE_MTE1, PIPE_MTE2, event_t(slot));
                int needed = CompactM ? (next.valid + 15) & ~15 : BM;
                int initialized = slot == 0 ? initialized0 : initialized1;
                if (initialized < needed) {
                    if (next.valid < needed) {
                        asc_fill_value_config cfg = { .config = uint64_t(1) | (uint64_t(needed * SK / 16) << 16) };
                        asc_fill_l1((__cbuf__ half *)(a1 + slot * ABytes), uint32_t(0), cfg);
                        asc_sync_pipe(PIPE_MTE2);
                    }
                    if (slot == 0) initialized0 = needed;
                    else initialized1 = needed;
                }
                asc_copy_gm2l1_nd2nz((__cbuf__ half *)(a1 + slot * ABytes),
                    (__gm__ half *)(a + (next.row * K + panel * SK) * 2),
                    1, uint16_t(next.valid), SK, 0, K, CompactM ? (next.valid + 15) & ~15 : BM, 1, 0);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, event_t(slot));
                if (step >= 2) asc_sync_wait(PIPE_MTE1, PIPE_MTE2, event_t(slot + 2));
                block_wait<PIPE_MTE2>( slot, false);
                for (int kp = 0; kp < (SK + 255) / 256; ++kp) {
                    int kb = kp * 256, kr = SK - kb < 256 ? SK - kb : 256;
                    for (int part = 0; part < Parts; ++part) {
                        int64_t off = int64_t(core) * (2 * BBytes) + slot * BBytes + part * SK * Width * 2 + kb * Width * 2;
                        asc_copy_gm2l1_nd2nz((__cbuf__ half *)(b1 + slot * BBytes + part * SK * Width * 2 + kb * 32),
                            (__gm__ half *)(workspace + off), 1, uint16_t(kr), Width, 0, Width, SK, 1, 0);
                    }
                }
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, event_t(slot + 2));
                // Publish every retirement; final credits are drained below.
                if (known < 0 || step + 2 < known) block_arrive<PIPE_MTE2>(slot, true);
                current = next;
            }
        }
    }
    for (int slot = 0; slot < 2; ++slot) {
        if (known < 0 && count > slot) {
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, event_t(slot));
            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, event_t(slot + 2));
        }
        if (madds > slot) asc_sync_wait(PIPE_M, PIPE_MTE1, event_t(slot));
    }
    if (!previous_unit) asc_sync_wait(PIPE_FIX, PIPE_M, event_t(0));
    if constexpr (FixBeforeImport) asc_sync_wait(PIPE_FIX, PIPE_MTE1, event_t(5));
    asc_sync_notify(PIPE_MTE2, PIPE_S, event_t(7)); asc_sync_wait(PIPE_MTE2, PIPE_S, event_t(7));
    asc_sync_notify(PIPE_MTE1, PIPE_S, event_t(7)); asc_sync_wait(PIPE_MTE1, PIPE_S, event_t(7));
    asc_sync_notify(PIPE_M, PIPE_S, event_t(7)); asc_sync_wait(PIPE_M, PIPE_S, event_t(7));
    asc_sync_notify(PIPE_FIX, PIPE_S, event_t(7)); asc_sync_wait(PIPE_FIX, PIPE_S, event_t(7));
}
