#pragma once

#include "kernel_operator.h"

namespace dsv41::mxfp4 {

// Per-K32 scales [K32,N] become [K16,N,16K]. Two strided UB copies
// duplicate each N row for its two K16 planes; Brcb broadcasts each half
// to one 32-byte block. This avoids indexed Gather and its large offset table.
template <uint32_t Width>
__aicore__ inline void BroadcastScaleNZ(AscendC::LocalTensor<half> output,
    AscendC::LocalTensor<half> source, AscendC::LocalTensor<half> repeated, uint32_t count)
{
    using namespace AscendC;
    static_assert(Width >= 16 && Width % 16 == 0);
    const DataCopyParams copy{uint16_t(count / (Width * 32)), uint16_t(Width / 16), 0, uint16_t(Width / 16)};
    DataCopy(repeated, source, copy);
    DataCopy(repeated[Width], source, copy);
    PipeBarrier<PIPE_V>();
    Brcb(output, repeated, uint8_t(count / 128), {1, 8});
    PipeBarrier<PIPE_V>();
}

template <uint32_t Width, uint32_t Count>
__aicore__ inline void MakeInputOffsets(AscendC::LocalTensor<int32_t> index)
{
    using namespace AscendC;
    CreateVecIndex(index, int32_t(0), uint32_t(16));
    PipeBarrier<PIPE_V>();
    ShiftLeft(index.ReinterpretCast<uint32_t>(), index.ReinterpretCast<uint32_t>(), 1U, 16);
    PipeBarrier<PIPE_V>();
    for (uint32_t length = 16; length < Width * 16; length *= 2) {
        Adds(index[length], index, int32_t(0), length);
        PipeBarrier<PIPE_V>();
    }
    for (uint32_t length = Width * 16; length < Count; length *= 2) {
        Adds(index[length], index, int32_t(length / Width * 2), length);
        PipeBarrier<PIPE_V>();
    }
}

}  // namespace dsv41::mxfp4
