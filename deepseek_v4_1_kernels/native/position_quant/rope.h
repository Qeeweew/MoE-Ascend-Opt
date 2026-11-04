// BF16 tail64 RoPE with compact FP32 trig. Only the rotated span is read or
// written in-place. Strided DMA packs a tile of heads/tokens into the UB.
#pragma once

template <uint32_t D>
__aicore__ inline void
rope_copy_in(TQue<QuePosition::VECIN, 2> &inputs, GlobalTensor<bfloat16_t> &x,
             GlobalTensor<float> &c, GlobalTensor<float> &s, int64_t job, int64_t tokens,
             uint32_t heads, uint32_t bh, uint32_t bt, int64_t head_groups, TEventID clear_ready) {
    constexpr uint32_t B = 64, R = 64;
    int64_t token = job / head_groups * bt;
    uint32_t head = job % head_groups * bh;
    uint32_t nt = tokens - token < bt ? tokens - token : bt,
             nh = heads - head < bh ? heads - head : bh;
    auto raw = inputs.AllocTensor<bfloat16_t>();
    // A non-power-of-two head count can leave holes between token rows.
    if (nh < bh) {
        Duplicate(raw.ReinterpretCast<half>(), half(0), nt * bh * R);
        SetFlag<HardEvent::V_MTE2>(clear_ready);
        WaitFlag<HardEvent::V_MTE2>(clear_ready);
    }
    if (nh == heads) {
        DataCopyPad(raw, x[token * heads * D + D - R],
                    {static_cast<uint16_t>(nt * nh), R * 2, (D - R) * 2, 0, 0}, {false, 0, 0, 0});
    } else
        for (uint32_t t = 0; t < nt; ++t) {
            DataCopyPad(raw[t * bh * R], x[((token + t) * heads + head) * D + D - R],
                        {static_cast<uint16_t>(nh), R * 2, (D - R) * 2, 0, 0}, {false, 0, 0, 0});
        }
    auto rc = raw.ReinterpretCast<float>()[B * R / 2];
    auto rs = rc[B * 32];
    DataCopy(rc, c[token * 32], nt * 32);
    DataCopy(rs, s[token * 32], nt * 32);
    inputs.EnQue(raw);
}

template <uint32_t D>
__global__ __aicore__ void
rope_tail_kernel(GM_ADDR input, GM_ADDR cosine, GM_ADDR sine, GM_ADDR output, GM_ADDR tables,
                 int64_t tokens, uint32_t heads, uint32_t bh, uint32_t bt, bool inverse) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t B = 64, R = 64;
    int64_t head_groups = (heads + bh - 1) / bh, jobs = ((tokens + bt - 1) / bt) * head_groups;
    if (GetBlockIdx() >= jobs)
        return;
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputs;
    TQue<QuePosition::VECOUT, 2> outputs;
    TBuf<TPosition::VECCALC> floats_, swapped_, trig_, swap_ids_, trig_ids_, prefix_;
    pipe.InitBuffer(inputs, 2, B * R * 2 + B * 32 * 4 * 2);
    pipe.InitBuffer(outputs, 2, B * R * 2);
    pipe.InitBuffer(floats_, B * R * 4);
    pipe.InitBuffer(swapped_, B * R * 4);
    pipe.InitBuffer(trig_, B * R * 4);
    pipe.InitBuffer(swap_ids_, B * R * 4);
    pipe.InitBuffer(trig_ids_, B * R * 4);
    pipe.InitBuffer(prefix_, 8 * (D - R) * 2);
    auto f = floats_.Get<float>(), sw = swapped_.Get<float>(), tr = trig_.Get<float>();
    auto swap_ids = swap_ids_.Get<int32_t>(), trig_ids = trig_ids_.Get<int32_t>();
    auto prefix = prefix_.Get<bfloat16_t>();
    GlobalTensor<bfloat16_t> x, y;
    GlobalTensor<float> c, s;
    GlobalTensor<int32_t> lut;
    x.SetGlobalBuffer((__gm__ bfloat16_t *)input);
    y.SetGlobalBuffer((__gm__ bfloat16_t *)output);
    c.SetGlobalBuffer((__gm__ float *)cosine);
    s.SetGlobalBuffer((__gm__ float *)sine);
    lut.SetGlobalBuffer((__gm__ int32_t *)tables);
    auto loaded = pipe.FetchEventID(HardEvent::MTE2_V);
    DataCopy(swap_ids, lut, R);
    DataCopy(trig_ids, lut[R], R);
    SetFlag<HardEvent::MTE2_V>(loaded);
    WaitFlag<HardEvent::MTE2_V>(loaded);
    uint32_t capacity = bh * bt * R;
    for (uint32_t n = R; n < capacity; n *= 2) {
        Adds(swap_ids[n], swap_ids, static_cast<int32_t>(n * 4), n);
        PipeBarrier<PIPE_V>();
    }
    for (uint32_t n = R; n < bt * R; n *= 2) {
        Adds(trig_ids[n], trig_ids, static_cast<int32_t>(n / 2 * 4), n);
        PipeBarrier<PIPE_V>();
    }
    auto prefix_ready = pipe.FetchEventID(HardEvent::MTE2_MTE3);
    auto prefix_reuse = pipe.FetchEventID(HardEvent::MTE3_MTE2);
    auto clear_ready = pipe.FetchEventID(HardEvent::V_MTE2);
    rope_copy_in<D>(inputs, x, c, s, GetBlockIdx(), tokens, heads, bh, bt, head_groups,
                    clear_ready);
    for (int64_t job = GetBlockIdx(); job < jobs; job += GetBlockNum()) {
        auto raw = inputs.DeQue<bfloat16_t>();
        if (job + GetBlockNum() < jobs)
            rope_copy_in<D>(inputs, x, c, s, job + GetBlockNum(), tokens, heads, bh, bt,
                            head_groups, clear_ready);
        int64_t token = job / head_groups * bt;
        uint32_t head = job % head_groups * bh;
        uint32_t nt = tokens - token < bt ? tokens - token : bt,
                 nh = heads - head < bh ? heads - head : bh;
        uint32_t n = nt * bh * R;
        auto rc = raw.ReinterpretCast<float>()[B * R / 2];
        auto rs = rc[B * 32];
        Cast(f, raw, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        Gather(sw, f, swap_ids.ReinterpretCast<uint32_t>(), 0, n);
        Gather(tr, rc, trig_ids.ReinterpretCast<uint32_t>(), 0, nt * R);
        PipeBarrier<PIPE_V>();
        // One expanded trig row per token; vector repeat broadcasts over heads.
        uint32_t loops = bh == 1 ? 1 : nt, repeats = bh == 1 ? nt : bh;
        BinaryRepeatParams brc = {1, 1, 1, 8, 8, static_cast<uint8_t>(bh == 1 ? 8 : 0)};
        for (uint32_t t = 0; t < loops; ++t)
            Mul(f[t * bh * R], f[t * bh * R], tr[t * R], R, repeats, brc);
        PipeBarrier<PIPE_V>();
        Gather(tr, rs, trig_ids.ReinterpretCast<uint32_t>(), 0, nt * R);
        PipeBarrier<PIPE_V>();
        for (uint32_t t = 0; t < loops; ++t)
            Mul(sw[t * bh * R], sw[t * bh * R], tr[t * R], R, repeats, brc);
        PipeBarrier<PIPE_V>();
        uint64_t mask[2] = {inverse ? 0xAAAAAAAAAAAAAAAAULL : 0x5555555555555555ULL, 0};
        Muls(sw, sw, -1.f, mask, nt * bh, {1, 1, 8, 8});
        PipeBarrier<PIPE_V>();
        Add(f, f, sw, n);
        PipeBarrier<PIPE_V>();
        auto out = outputs.AllocTensor<bfloat16_t>();
        Cast(out, f, RoundMode::CAST_RINT, n);
        PipeBarrier<PIPE_V>();
        inputs.FreeTensor(raw);
        outputs.EnQue(out);
        out = outputs.DeQue<bfloat16_t>();
        if (nh == heads) {
            DataCopyPad(y[token * heads * D + D - R], out,
                        {static_cast<uint16_t>(nt * nh), R * 2, 0, (D - R) * 2, 0});
        } else
            for (uint32_t t = 0; t < nt; ++t) {
                DataCopyPad(y[((token + t) * heads + head) * D + D - R], out[t * bh * R],
                            {static_cast<uint16_t>(nh), R * 2, 0, (D - R) * 2, 0});
            }
        outputs.FreeTensor(out);
        if (input != output) {
            // Preserve the non-rotated prefix bit-for-bit for out-of-place API.
            uint32_t rows = nh == heads ? nt * nh : nh;
            uint32_t loops = nh == heads ? 1 : nt;
            for (uint32_t t = 0; t < loops; ++t)
                for (uint32_t r = 0; r < rows; r += 8) {
                    uint32_t count = rows - r < 8 ? rows - r : 8;
                    int64_t at = nh == heads ? token * heads + r : (token + t) * heads + head + r;
                    DataCopyPad(prefix, x[at * D],
                                {static_cast<uint16_t>(count), (D - R) * 2, R * 2, 0, 0},
                                {false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_MTE3>(prefix_ready);
                    WaitFlag<HardEvent::MTE2_MTE3>(prefix_ready);
                    DataCopyPad(y[at * D], prefix,
                                {static_cast<uint16_t>(count), (D - R) * 2, 0, R * 2, 0});
                    SetFlag<HardEvent::MTE3_MTE2>(prefix_reuse);
                    WaitFlag<HardEvent::MTE3_MTE2>(prefix_reuse);
                }
        }
    }
}
