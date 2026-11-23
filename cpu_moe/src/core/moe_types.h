#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace cpu_moe {
// The extension also builds with -ffast-math. Classify the bits so NaN and
// infinity remain invalid even when the compiler assumes finite arithmetic.
inline bool finite_float(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits & 0x7f800000u) != 0x7f800000u;
}

struct MoeConfig {
    int experts, hidden, intermediate;
    // CPU-internal TP: all shards execute in this process and reduce on CPU.
    int tp_size = 4;
    // Empty: use the first tp_size NUMA nodes. Explicit nodes define the shards.
    std::vector<int> nodes;
    // 0: 20 workers per NUMA shard, limited by the shared thread pool size.
    int threads_per_node = 0;
    float swiglu_limit = 10.f;
    // MXFP4 optionally exposes an FP32 reference handoff. G32 always uses BF16.
    bool bf16_handoff = true;
};

struct MoeStats {
    double elapsed_ms = 0;
    size_t streamed_weight_bytes = 0;  // Once per active expert, all three projections.
    int active_experts = 0, routes = 0, nodes = 0, active_threads = 0;
};
}  // namespace cpu_moe
