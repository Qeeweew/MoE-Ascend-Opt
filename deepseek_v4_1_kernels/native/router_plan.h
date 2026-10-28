// Linear expert bucketing. Kernel boundaries publish cross-core data; no host waits.
#pragma once

template <uint32_t E> struct RouteHistogram {
    TBuf<TPosition::VECCALC> h_, sum_, pad_, own_, tmp_, base_;
    LocalTensor<int32_t> h, sum, pad, own, tmp, base;
    __aicore__ inline void Init(TPipe &p, GM_ADDR address, int32_t owner) {
        uint32_t cores = GetBlockNum();
        p.InitBuffer(h_, cores * E * 4);
        p.InitBuffer(sum_, E * 4);
        p.InitBuffer(pad_, E * 4);
        p.InitBuffer(own_, E * 4);
        p.InitBuffer(tmp_, E * 4);
        p.InitBuffer(base_, E * 4);
        h = h_.Get<int32_t>();
        sum = sum_.Get<int32_t>();
        pad = pad_.Get<int32_t>();
        own = own_.Get<int32_t>();
        tmp = tmp_.Get<int32_t>();
        base = base_.Get<int32_t>();
        GlobalTensor<int32_t> gm;
        gm.SetGlobalBuffer((__gm__ int32_t *)address);
        DataCopy(h, gm, cores * E);
        auto load = p.FetchEventID(HardEvent::MTE2_V);
        SetFlag<HardEvent::MTE2_V>(load);
        WaitFlag<HardEvent::MTE2_V>(load);
        Duplicate(sum, 0, E);
        Duplicate(pad, 0, E);
        Duplicate(own, 0, E);
        PipeBarrier<PIPE_V>();
        for (uint32_t c = 0; c < cores; ++c) {
            Add(sum, sum, h[c * E], E);
            Adds(tmp, h[c * E], 15, E);
            PipeBarrier<PIPE_V>();
            ShiftRight(tmp.ReinterpretCast<uint32_t>(), tmp.ReinterpretCast<uint32_t>(),
                       uint32_t(4), E);
            PipeBarrier<PIPE_V>();
            ShiftLeft(tmp.ReinterpretCast<uint32_t>(), tmp.ReinterpretCast<uint32_t>(), uint32_t(4),
                      E);
            PipeBarrier<PIPE_V>();
            Add(pad, pad, tmp, E);
            if (static_cast<int32_t>(c) < owner)
                Add(own, own, tmp, E);
            PipeBarrier<PIPE_V>();
        }
        auto vs = p.FetchEventID(HardEvent::V_S);
        SetFlag<HardEvent::V_S>(vs);
        WaitFlag<HardEvent::V_S>(vs);
        int32_t prefix = 0;
        for (uint32_t e = 0; e < E; ++e) {
            base.SetValue(e, prefix + own.GetValue(e));
            prefix += pad.GetValue(e);
        }
    }
};

template <uint32_t E, uint32_t K, uint32_t R>
__global__ __aicore__ void route_fragments(GM_ADDR ids, GM_ADDR ranks, GM_ADDR hist,
                                           GM_ADDR fragments, GM_ADDR counts, GM_ADDR offsets,
                                           int64_t rows) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe p;
    RouteHistogram<E> h;
    h.Init(p, hist, GetBlockIdx());
    TBuf<TPosition::VECCALC> ids_, ranks_;
    p.InitBuffer(ids_, 256 * 4);
    p.InitBuffer(ranks_, 256 * 4);
    auto id = ids_.Get<int32_t>();
    auto rank = ranks_.Get<int32_t>();
    GlobalTensor<int32_t> gi, gr, gc;
    GlobalTensor<int64_t> gf, go;
    gi.SetGlobalBuffer((__gm__ int32_t *)ids);
    gr.SetGlobalBuffer((__gm__ int32_t *)ranks);
    gc.SetGlobalBuffer((__gm__ int32_t *)counts);
    gf.SetGlobalBuffer((__gm__ int64_t *)fragments);
    go.SetGlobalBuffer((__gm__ int64_t *)offsets);
    if (GetBlockIdx() == 0) {
        int64_t prefix = 0;
        for (uint32_t e = 0; e < E; ++e) {
            go.SetValue(e, prefix);
            prefix += h.sum.GetValue(e);
        }
        go.SetValue(E, prefix);
        auto sv = p.FetchEventID(HardEvent::S_V);
        SetFlag<HardEvent::S_V>(sv);
        WaitFlag<HardEvent::S_V>(sv);
        auto store = p.FetchEventID(HardEvent::V_MTE3);
        SetFlag<HardEvent::V_MTE3>(store);
        WaitFlag<HardEvent::V_MTE3>(store);
        DataCopy(gc, h.sum, E);
    }
    int64_t groups = (rows + R - 1) / R, per_core = (groups + GetBlockNum() - 1) / GetBlockNum();
    int64_t first = GetBlockIdx() * per_core * R * K;
    int64_t end = (GetBlockIdx() + 1) * per_core * R * K;
    if (end > rows * K)
        end = rows * K;
    auto ready = p.FetchEventID(HardEvent::MTE2_S);
    auto reuse = p.FetchEventID(HardEvent::S_MTE2);
    for (int64_t at = first; at < end; at += 256) {
        uint32_t n = end - at < 256 ? end - at : 256;
        DataCopyPad(id, gi[at], {1, n * 4, 0, 0, 0}, {false, 0, 0, 0});
        DataCopyPad(rank, gr[at], {1, n * 4, 0, 0, 0}, {false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(ready);
        WaitFlag<HardEvent::MTE2_S>(ready);
        for (uint32_t j = 0; j < n; ++j) {
            int32_t e = id.GetValue(j);
            if (e >= 0)
                gf.SetValue(h.base.GetValue(e) + rank.GetValue(j), at + j);
        }
        SetFlag<HardEvent::S_MTE2>(reuse);
        WaitFlag<HardEvent::S_MTE2>(reuse);
    }
    // Scalar GM writes must be published before the following DMA reader.
    DataCacheCleanAndInvalid<int64_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(gf);
}

template <uint32_t E>
__global__ __aicore__ void route_compact(GM_ADDR hist, GM_ADDR fragments, GM_ADDR offsets,
                                         GM_ADDR order) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe p;
    RouteHistogram<E> h;
    h.Init(p, hist, -1);
    TBuf<TPosition::VECCALC> data_;
    p.InitBuffer(data_, 1024 * 8);
    auto data = data_.Get<int64_t>();
    GlobalTensor<int64_t> gf, go, gy;
    gf.SetGlobalBuffer((__gm__ int64_t *)fragments);
    go.SetGlobalBuffer((__gm__ int64_t *)offsets);
    gy.SetGlobalBuffer((__gm__ int64_t *)order);
    auto ready = p.FetchEventID(HardEvent::MTE2_MTE3);
    auto reuse = p.FetchEventID(HardEvent::MTE3_MTE2);
    // One writer per expert. DataCopyPad writes exactly n*8 bytes even when
    // neighboring experts share a 32-byte block in the compact output.
    for (uint32_t e = GetBlockIdx(); e < E; e += GetBlockNum()) {
        int64_t src = h.base.GetValue(e), dst = go.GetValue(e);
        for (uint32_t c = 0; c < GetBlockNum(); ++c) {
            int32_t count = h.h.GetValue(c * E + e);
            for (int32_t at = 0; at < count; at += 1024) {
                uint32_t n = count - at < 1024 ? count - at : 1024;
                DataCopyPad(data, gf[src + at], {1, n * 8, 0, 0, 0}, {false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_MTE3>(ready);
                WaitFlag<HardEvent::MTE2_MTE3>(ready);
                DataCopyPad(gy[dst + at], data, {1, n * 8, 0, 0, 0});
                SetFlag<HardEvent::MTE3_MTE2>(reuse);
                WaitFlag<HardEvent::MTE3_MTE2>(reuse);
            }
            src += (count + 15) & ~15;
            dst += count;
        }
    }
}

extern "C" void dsv41_router_plan_launch(void *s, uint32_t b, uint8_t *x, uint8_t *bias,
                                         uint8_t *ids, uint8_t *w, uint8_t *live, int64_t m,
                                         uint32_t e, float factor, uint8_t *alt, uint8_t *images,
                                         uint8_t *hist, uint8_t *ranks, uint8_t *fragments,
                                         uint8_t *counts, uint8_t *offsets, uint8_t *order) {
    if (e == 384) {
        router_kernel<384, 6, 4, true>
            <<<b, nullptr, s>>>(x, bias, ids, w, live, m, factor, alt, images, hist, ranks);
        route_fragments<384, 6, 4>
            <<<b, nullptr, s>>>(ids, ranks, hist, fragments, counts, offsets, m);
        route_compact<384><<<b, nullptr, s>>>(hist, fragments, offsets, order);
    } else {
        router_kernel<128, 3, 8, true>
            <<<b, nullptr, s>>>(x, bias, ids, w, live, m, factor, alt, images, hist, ranks);
        route_fragments<128, 3, 8>
            <<<b, nullptr, s>>>(ids, ranks, hist, fragments, counts, offsets, m);
        route_compact<128><<<b, nullptr, s>>>(hist, fragments, offsets, order);
    }
}
