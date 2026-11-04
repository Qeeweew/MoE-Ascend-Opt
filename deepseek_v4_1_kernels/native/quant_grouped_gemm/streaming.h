// Microtile producer for panels whose complete decoded double buffer cannot
// fit UB. Publish one microtile while decoding the next into a second buffer.
template<bool Int4, int Metadata>
__aicore__ __attribute__((always_inline)) inline void vector_streaming(__gm__ uint8_t *packed, __gm__ uint8_t *scales,
    __gm__ uint8_t *routing, __gm__ uint8_t *workspace,
    int experts, int metadata, int64_t capacity, int cores) {
    constexpr int MK = Int4 ? GMM_MK : GMM_MX_MK;
    constexpr int MicroBytes = MK * Width * 2;
    constexpr int Scale = 2 * CodeBytes;
    constexpr int Absolute = Scale + 2 * ScaleBytes + 256;
    constexpr int Decoded = Int4 ? Scale + 2 * ScaleBytes : Absolute + MicroBytes + 256;
    constexpr int Mask = Decoded + 2 * MicroBytes + 256;
    constexpr int Threshold = Mask + MicroBytes + 256;
    constexpr int Micros = LocalParts * (Rows / MK);
    static_assert((Int4 ? Mask : Threshold + MicroBytes) <= 196608);
    auto raw = (__ubuf__ uint8_t *)0;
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
    const int64_t known = schedule.known_steps(core, cores);
    int64_t count = known;
    for (int64_t step = 0; count < 0 || step < count + 1; ++step) {
        if (count < 0 || step < count) {
            int panel = step % Panels;
            if (panel == 0 && !schedule.next(core + step / Panels * cores, tile)) count = step;
            else {
                int slot = step & 1;
                if (step >= 2) asc_sync_wait(PIPE_V, PIPE_MTE2, event_t(slot));
                int64_t col = tile.col + (SplitN ? sid * LocalParts * Width : 0);
                int koff, packed_panel;
                if constexpr (SK > PK) { koff = 0; packed_panel = panel * 2 + sid; }
                else {
                    koff = (panel % (PK / SK)) * SK + (SplitN ? 0 : sid * Rows);
                    packed_panel = panel / (PK / SK);
                }
                int64_t base = int64_t(packed_panel) * N + col;
                int64_t poff = tile.expert * (int64_t(K) * N / 2) + base * (PK / 2) + koff * Width / 2;
                int64_t soff = tile.expert * (int64_t(K) * N / 16) + base * (PK / 16) + koff / 32 * Width * 2;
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
        int64_t g = step - 1;
        if (step >= 1 && (count < 0 || g < count)) {
            int slot = g & 1;
            if (g >= 2) block_wait<PIPE_MTE3>(slot, true);
            asc_sync_wait(PIPE_MTE2, PIPE_V, event_t(slot));
            auto ss = (__ubuf__ half *)(scale + slot * ScaleBytes);
            for (int micro = 0; micro < Micros; ++micro) {
                int64_t q = g * Micros + micro;
                int ds = q & 1;
                int part = micro / (Rows / MK), row = micro % (Rows / MK) * MK;
                if (q >= 2) asc_sync_wait(PIPE_MTE3, PIPE_V, event_t(ds));
                auto d = (__ubuf__ half *)(decoded + ds * MicroBytes);
                asc_int42half(d, (__ubuf__ int4b_t *)(raw + slot * CodeBytes + micro * MicroBytes / 4), uint32_t(MK * Width));
                if (micro == Micros - 1 && (known < 0 || g + 2 < known))
                    asc_sync_notify(PIPE_V, PIPE_MTE2, event_t(slot));
                if constexpr (!Int4) {
                    asc_sync_pipe(PIPE_V);
                    asc_set_mask_norm();
                    asc_set_vector_mask(~uint64_t(0), ~uint64_t(0));
                    asc_and(absolute, (__ubuf__ int16_t *)d, mask, uint8_t(MK * Width / 128), 1, 1, 1, 8, 8, 8);
                    asc_sync_pipe(PIPE_V);
                    asc_sub_relu(absolute, absolute, threshold, uint8_t(MK * Width / 128), 1, 1, 1, 8, 8, 8);
                    asc_sync_pipe(PIPE_V);
                    asc_add((__ubuf__ int16_t *)d, (__ubuf__ int16_t *)d, absolute, uint32_t(MK * Width));
                }
                if (micro == 0) asc_sync_wait(PIPE_MTE2, PIPE_V, event_t(slot + 2));
                asc_sync_pipe(PIPE_V);
                asc_set_mask_norm();
                asc_set_vector_mask(Width == 128 ? ~uint64_t(0) : uint64_t(0), ~uint64_t(0));
                #pragma unroll
                for (int kk = 0; kk < MK; kk += 32) {
                    auto s = ss + part * (ScalePartBytes / 2) + (row + kk) / 32 * Width;
                    asc_mul(d + kk * Width, d + kk * Width, s, uint8_t(MK < 32 ? MK : 32), 1, 1, 1, Width / 16, Width / 16, 0);
                }
                if (micro == Micros - 1 && (known < 0 || g + 2 < known))
                    asc_sync_notify(PIPE_V, PIPE_MTE2, event_t(slot + 2));
                asc_sync_notify(PIPE_V, PIPE_MTE3, event_t(ds));
                asc_sync_wait(PIPE_V, PIPE_MTE3, event_t(ds));
                int64_t off = int64_t(core) * (2 * BBytes) + slot * BBytes
                    + (SplitN ? sid * LocalParts * SK * Width * 2 : sid * Rows * Width * 2)
                    + part * SK * Width * 2 + row * Width * 2;
                asc_copy_ub2gm(workspace + off, decoded + ds * MicroBytes, uint32_t(MicroBytes));
                asc_sync_notify(PIPE_MTE3, PIPE_V, event_t(ds));
            }
            block_arrive<PIPE_MTE3>(slot, false);
        }
    }
    for (int slot = 0; slot < 2; ++slot) {
        if (known < 0 && count > slot) {
            asc_sync_wait(PIPE_V, PIPE_MTE2, event_t(slot));
            asc_sync_wait(PIPE_V, PIPE_MTE2, event_t(slot + 2));
            block_wait<PIPE_MTE3>(slot, true);
        }
        if (count * Micros > slot) asc_sync_wait(PIPE_MTE3, PIPE_V, event_t(slot));
    }
    asc_sync_notify(PIPE_MTE3, PIPE_S, event_t(7));
    asc_sync_wait(PIPE_MTE3, PIPE_S, event_t(7));
}
