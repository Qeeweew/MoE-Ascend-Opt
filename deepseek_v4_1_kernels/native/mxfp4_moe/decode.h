#pragma once

#include "kernel_operator.h"
#include "catlass/arch/resource.hpp"
#include "catlass/layout/layout.hpp"
#include "broadcast.h"
#include "config.h"

namespace dsv41::mxfp4 {

// AIV prologue for the Catlass ping-pong Cube pipeline. Output is native nZ,
// so the Cube imports it with ordinary DMA, without an ND-to-NZ conversion.
// 910B has no physical AIV UB->AIC L1 path: its TSCM API is software emulation
// through GM. We use an explicit bounded two-panel mailbox instead.
template <uint32_t BlockK, uint32_t BlockN>
class DecodeNZ {
public:
    using ElementSrc = AscendC::int4b_t;
    using ElementDst = half;
    using LayoutSrc = Catlass::layout::nZ;
    using LayoutDst = Catlass::layout::nZ;
    static constexpr uint32_t Width = BlockN / 2;
    static constexpr uint32_t Elements = BlockK * Width;
    static constexpr uint32_t Micro = BlockK == 256 && BlockN == 256 ? 4096 : Elements < 8192 ? Elements : 8192;
    static constexpr uint32_t SlotBytes = Elements / 2 + (Elements / 16 + 511) / 512 * 512 + Elements * 2;
    static constexpr uint32_t UbBytes = 2 * SlotBytes + 4 * Micro + Micro / 8 + 512;
    static_assert(UbBytes <= 196608, "MXFP4 decoder exceeds the 910B UB capacity");
    struct Params { GM_ADDR scales; uint32_t logicalK; };

    __aicore__ inline DecodeNZ(const Catlass::Arch::Resource<Catlass::Arch::AtlasA2> &resource,
                              const Params &params)
    {
        if constexpr (g_coreType == AscendC::AIV) {
            scales_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(params.scales));
            logicalK_ = params.logicalK;
            uint32_t offset = 0;
            for (uint32_t i = 0; i < 2; ++i) {
                raw_[i] = resource.ubBuf.template GetBufferByByte<ElementSrc>(offset);
                offset += Elements / 2;
                scale_[i] = resource.ubBuf.template GetBufferByByte<half>(offset);
                offset += (Elements / 16 + 511) / 512 * 512;
                decoded_[i] = resource.ubBuf.template GetBufferByByte<half>(offset);
                offset += Elements * 2;
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(i);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(i);
            }
            // Binary vector inputs use opposite 256-byte halves of the UB
            // bank-group period. Both decoded slots are aligned to 512 bytes.
            offset += 256;
            absolute_ = resource.ubBuf.template GetBufferByByte<half>(offset);
            offset += Micro * 2;
            offset += 256;
            threshold_ = resource.ubBuf.template GetBufferByByte<int16_t>(offset);
            offset += Micro * 2;
            repeatedScale_ = resource.ubBuf.template GetBufferByByte<half>(offset);
            AscendC::Duplicate(threshold_, int16_t(0x4400), Micro);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline ~DecodeNZ()
    {
        if constexpr (g_coreType == AscendC::AIV) {
            for (uint32_t i = 0; i < 2; ++i) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(i);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(i);
            }
        }
    }

    __aicore__ inline void SetScale(uint64_t offset)
    {
        scaleOffset_ = offset;
        kPosition_ = 0;
        prefetched_ = false;
    }

    __aicore__ inline void operator()(const AscendC::GlobalTensor<half> &dst, const LayoutDst &dstLayout,
                                     const AscendC::GlobalTensor<ElementSrc> &src, const LayoutSrc &srcLayout)
    {
        using namespace AscendC;
        const uint32_t rows = srcLayout.orgShape(0);
        const uint32_t n = srcLayout.stride(1) / 16;
        const uint32_t count = rows * Width;
        const uint32_t slot = slot_;
        const auto raw = raw_[slot];
        const auto scale = scale_[slot];
        auto decoded = decoded_[slot];
        if (!prefetched_) LoadPanel(slot, src, rows, n, scaleOffset_);
        const uint32_t nextRows = min(BlockK, logicalK_ - kPosition_ - rows);
        prefetched_ = nextRows != 0;
        if (prefetched_) {
            // MTE2 fills the other compressed slot while V decodes this one.
            // Its free flag belongs to the last vector read, independently
            // of the decoded mailbox's MTE3 retirement flag.
            LoadPanel(slot ^ 1, src[uint64_t(rows) * n], nextRows, n,
                      scaleOffset_ + uint64_t(rows / 32) * n);
        }
        WaitFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE3_V>(slot);

        // Signed ranks [-7,7] encode twice E2M1. A half-bit correction maps
        // {5,6,7} to {6,8,12}; the same correction preserves negative signs.
        // Decode bounded micro-panels and reuse the bit-correction temporary
        // for scale broadcast after its last consumer.
        for (uint32_t begin = 0; begin < count; begin += Micro) {
            const uint32_t length = min(Micro, count - begin);
            auto values = decoded[begin];
            Cast(values, raw[begin], RoundMode::CAST_NONE, length);
            PipeBarrier<PIPE_V>();
            Abs(absolute_, values, length);
            PipeBarrier<PIPE_V>();
            auto correction = absolute_.template ReinterpretCast<int16_t>();
            auto bits = values.template ReinterpretCast<int16_t>();
            SubRelu(correction, correction, threshold_, length);
            PipeBarrier<PIPE_V>();
            Add(bits, bits, correction, length);
            PipeBarrier<PIPE_V>();
            BroadcastScaleNZ<Width>(absolute_, scale[begin / 32], repeatedScale_, length);
            Mul(values, values, absolute_, length);
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE2>(slot);
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(dst[GetSubBlockIdx() * Width * 16], decoded,
                 {uint16_t(rows / 16), uint16_t(Width), 0, uint16_t(BlockN - Width)});
        SetFlag<HardEvent::MTE3_V>(slot);
        slot_ ^= 1;
        scaleOffset_ += uint64_t(rows / 32) * n;
        kPosition_ += rows;
    }

private:
    __aicore__ inline void LoadPanel(uint32_t slot, const AscendC::GlobalTensor<ElementSrc> &src,
                                    uint32_t rows, uint32_t n, uint64_t scaleBase)
    {
        using namespace AscendC;
        const uint32_t sid = GetSubBlockIdx();
        const uint64_t packedOffset = BlockN == 256 ? uint64_t(sid) * Width * logicalK_ : sid * Width * 16;
        const uint64_t scaleOffset = BlockN == 256 ? uint64_t(sid) * Width * logicalK_ / 32 : sid * Width;
        WaitFlag<HardEvent::V_MTE2>(slot);
        // The payload uses FP16-sized 16x16 fractals. Each int4 DMA block
        // contains 64 ranks, so a K16 plane consumes Width/4 blocks.
        DataCopy(raw_[slot], src[packedOffset],
                 {uint16_t(rows / 16), uint16_t(Width / 4), uint16_t((n - Width) / 4), 0});
        DataCopy(scale_[slot], scales_[scaleBase + scaleOffset],
                 {uint16_t(rows / 32), uint16_t(Width / 16), uint16_t((n - Width) / 16), 0});
        SetFlag<HardEvent::MTE2_V>(slot);
    }

    AscendC::GlobalTensor<half> scales_;
    AscendC::LocalTensor<ElementSrc> raw_[2];
    AscendC::LocalTensor<half> scale_[2], decoded_[2], absolute_, repeatedScale_;
    AscendC::LocalTensor<int16_t> threshold_;
    uint64_t scaleOffset_{0};
    uint32_t slot_{0};
    uint32_t logicalK_{0};
    uint32_t kPosition_{0};
    bool prefetched_{false};
};

}  // namespace dsv41::mxfp4
