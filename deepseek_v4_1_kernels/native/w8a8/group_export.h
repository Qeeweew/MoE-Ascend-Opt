#pragma once
#include <c_api/asc_simd.h>

namespace w8a8 {
// CANN 9.1's C++ FixpipeL0C2GMImpl resets ND/quant state and unconditionally
// drains PIPE_FIX on every call. A grouped dot requires two independent C0
// slots to overlap Cube and FIX, so only this export stage uses the public
// Ascend C API. It never owns L0C credits or introduces a general fence.
inline constexpr uint8_t kGroupExportUnitFlag = 3;

__aicore__ inline void configure_group_export(uint32_t group_elements) {
    asc_set_l0c_copy_params(1, 0, 0);
    // IEEE FP32 encodings of 2/256 and 2/128; one FP16 round per INT32 group.
    set_quant_pre(group_elements == 256 ? uint64_t(0x3c000000) : uint64_t(0x3c800000));
    constexpr uint8_t kStatePublication = 0;
    // HardEvent omits S_FIX; publish the private FIX state directly.
    set_flag(PIPE_S, PIPE_FIX, ::event_t(kStatePublication));
    wait_flag(PIPE_S, PIPE_FIX, ::event_t(kStatePublication));
}

} // namespace w8a8
