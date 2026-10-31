#pragma once

#include "kernel_operator.h"
#include "launch.h"
#include "broadcast.h"

namespace dsv41::mxfp4 {

// Small-M path: decode in UB and accumulate half x half directly into FP32
// vector lanes. It does not publish decoded weights to GM or pad M to 16.
// Each AIV owns complete output columns and performs its full K reduction.
class VectorGemm {
public:
    static constexpr uint32_t KTile = 512;
    static constexpr uint32_t NTile = 16;
    static constexpr uint32_t Count = KTile * NTile;
    static constexpr uint32_t UbBytes = Count * 17 + Count / 4 + KTile * 4 + 512 + 64;
    static_assert(UbBytes <= 196608, "MXFP4 vector GEMM exceeds the 910B UB capacity");

    __aicore__ inline VectorGemm()
    {
        using namespace AscendC;
        pipe_.InitBuffer(rawBuffer_, Count);
        pipe_.InitBuffer(scaleBuffer_, Count / 8);
        pipe_.InitBuffer(decodedBuffer_, Count * 4);
        pipe_.InitBuffer(bankPaddingA_, 256);
        pipe_.InitBuffer(temporaryBuffer_, Count * 2);
        pipe_.InitBuffer(bankPaddingB_, 256);
        pipe_.InitBuffer(thresholdBuffer_, Count * 2);
        pipe_.InitBuffer(inputBuffer_, KTile * 4);
        pipe_.InitBuffer(repeatedScaleBuffer_, Count / 8);
        pipe_.InitBuffer(inputIndexBuffer_, Count * 4);
        pipe_.InitBuffer(accumulatorBuffer_, Count * 4);
        pipe_.InitBuffer(resultBuffer_, 16 * 4);
        auto inputIndex = inputIndexBuffer_.Get<int32_t>();
        MakeInputOffsets<NTile, Count>(inputIndex);
        Duplicate(thresholdBuffer_.Get<int16_t>(), int16_t(0x4400), Count);
        PipeBarrier<PIPE_V>();
        for (uint32_t slot = 0; slot < 2; ++slot) SetFlag<HardEvent::V_MTE2>(slot);
    }

    __aicore__ inline ~VectorGemm()
    {
        for (uint32_t slot = 0; slot < 2; ++slot)
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(slot);
    }

    __aicore__ inline void Compute(const Arguments &args, uint32_t expert, uint64_t row, uint32_t col)
    {
        using namespace AscendC;
        GlobalTensor<int4b_t> packed;
        GlobalTensor<half> scales, input, output;
        packed.SetGlobalBuffer((__gm__ int4b_t *)args.packed);
        scales.SetGlobalBuffer((__gm__ half *)args.scales);
        input.SetGlobalBuffer((__gm__ half *)args.x);
        output.SetGlobalBuffer((__gm__ half *)args.out);
        const uint32_t pn = args.n % 128 == 0 ? 128 : 64;
        const uint64_t base = uint64_t(expert) * args.k * args.n + uint64_t(col / pn) * pn * args.k;
        auto temporary = temporaryBuffer_.Get<half>();
        auto accumulator = accumulatorBuffer_.Get<float>();
        auto threshold = thresholdBuffer_.Get<int16_t>();
        Duplicate(accumulator, 0.0f, Count);
        PipeBarrier<PIPE_V>();
        for (uint32_t begin = 0, generation = 0; begin < args.k; begin += KTile, ++generation) {
            const uint32_t slot = generation % 2;
            const uint32_t k = min(KTile, args.k - begin);
            const uint32_t count = k * NTile;
            auto raw = rawBuffer_.Get<int4b_t>()[slot * Count];
            auto scale = scaleBuffer_.Get<half>()[slot * Count / 32];
            auto decoded = decodedBuffer_.Get<half>()[slot * Count];
            auto x = inputBuffer_.Get<half>()[slot * KTile];
            WaitFlag<HardEvent::V_MTE2>(slot);
            DataCopy(raw, packed[base + uint64_t(begin) * pn + (col % pn) * 16],
                     {uint16_t(k / 16), 4, uint16_t((pn - NTile) / 4), 0});
            DataCopy(scale, scales[base / 32 + uint64_t(begin / 32) * pn + col % pn],
                     {uint16_t(k / 32), 1, uint16_t((pn - NTile) / 16), 0});
            DataCopy(x, input[row * args.k + begin], k);
            SetFlag<HardEvent::MTE2_V>(slot); WaitFlag<HardEvent::MTE2_V>(slot);
            Cast(decoded, raw, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            Abs(temporary, decoded, count);
            PipeBarrier<PIPE_V>();
            auto correction = temporary.ReinterpretCast<int16_t>();
            auto bits = decoded.ReinterpretCast<int16_t>();
            SubRelu(correction, correction, threshold, count);
            PipeBarrier<PIPE_V>();
            Add(bits, bits, correction, count);
            PipeBarrier<PIPE_V>();
            BroadcastScaleNZ<NTile>(temporary, scale, repeatedScaleBuffer_.Get<half>(), count);
            Mul(decoded, decoded, temporary, count);
            PipeBarrier<PIPE_V>();
            Gather(temporary, x, inputIndexBuffer_.Get<uint32_t>(), 0, count);
            PipeBarrier<PIPE_V>();
            MulAddDst(accumulator, decoded, temporary, count);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(slot);
        }
        // Sum K16 planes, then the 16 K lanes within each output column.
        for (uint32_t length = Count / 2; length >= 256; length /= 2) {
            Add(accumulator, accumulator, accumulator[length], length);
            PipeBarrier<PIPE_V>();
        }
        auto result = resultBuffer_.Get<float>();
        WholeReduceSum(result, accumulator, uint64_t(16), uint8_t(16), 1, 1, 2);
        PipeBarrier<PIPE_V>();
        Cast(temporary, result, RoundMode::CAST_RINT, 16);
        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(output[row * args.n + col], temporary, 16);
        SetFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(0);
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> rawBuffer_, scaleBuffer_, decodedBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> temporaryBuffer_, thresholdBuffer_, inputBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> repeatedScaleBuffer_, inputIndexBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> accumulatorBuffer_, resultBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bankPaddingA_, bankPaddingB_;
};

__aicore__ inline void RunVector(const Arguments &args, uint32_t active)
{
    using namespace AscendC;
    VectorGemm gemv;
    GlobalTensor<int64_t> routing;
    routing.SetGlobalBuffer((__gm__ int64_t *)args.routing);
    const uint32_t core = GetBlockIdx();
    const uint32_t cores = GetBlockNum() * GetSubBlockNum();
    const uint32_t ntiles = args.n / VectorGemm::NTile;
    uint64_t prefix = 0;
    int64_t previous = 0;
    for (uint32_t visit = 0; visit < active; ++visit) {
        const uint32_t desc = 4 + visit * 4;
        const uint32_t expert = args.metadata ? uint32_t(routing.GetValue(desc)) : visit;
        const int64_t begin = args.metadata ? routing.GetValue(desc + 1) : previous;
        const int64_t end = args.metadata ? begin + routing.GetValue(desc + 2) : routing.GetValue(visit);
        previous = end;
        if (expert >= args.experts || begin < 0 || end < begin || end > args.capacity) continue;
        const uint64_t tasks = uint64_t(end - begin) * ntiles;
        const uint32_t first = (core + cores - prefix % cores) % cores;
        for (uint64_t task = first; task < tasks; task += cores)
            gemv.Compute(args, expert, uint64_t(begin) + task / ntiles, uint32_t(task % ntiles) * VectorGemm::NTile);
        prefix += tasks;
    }
}

}  // namespace dsv41::mxfp4
