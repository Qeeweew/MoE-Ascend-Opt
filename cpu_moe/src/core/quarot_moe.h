#pragma once
#include "moe_types.h"
#include <cstdint>
#include <memory>

namespace quarot_g32 {
class MoE {
public:
    explicit MoE(cpu_moe::MoeConfig config);
    ~MoE();
    const cpu_moe::MoeConfig& config() const;
    void load_expert(int id, const uint8_t* w1, const uint8_t* s1,
                     const uint8_t* w3, const uint8_t* s3,
                     const uint8_t* w2, const uint8_t* s2);
    size_t packed_bytes() const;
    // Byte lengths of the six SGLang G32 tensors (codes, factors, units for
    // fused gate/up then down). The streaming slot is their concatenation.
    std::vector<int64_t> packed_layout() const;
    void copy_expert_packed_npu(int expert, uint8_t* output, size_t bytes) const;
    cpu_moe::MoeStats forward(int m, int topk, const float* input, const int32_t* ids,
                              const float* weights, float* output) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace quarot_g32
