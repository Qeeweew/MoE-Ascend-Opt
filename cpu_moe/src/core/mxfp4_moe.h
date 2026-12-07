#pragma once

#include "moe_types.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace mxfp4 {

using cpu_moe::MoeConfig;
using cpu_moe::MoeStats;

// Load complete expert matrices. Intermediate rows/columns are split over NUMA
// shards internally. forward reduces every shard on CPU and returns the full
// FP32 output; no process group or device collective is required.
class MoE {
public:
    explicit MoE(MoeConfig config);
    ~MoE();
    MoE(const MoE&) = delete;
    MoE& operator=(const MoE&) = delete;
    const MoeConfig& config() const;
    void load_expert(int expert, const uint8_t* w1, const uint8_t* s1,
                     const uint8_t* w3, const uint8_t* s3,
                     const uint8_t* w2, const uint8_t* s2);
    // ids [M,topk], -1 masks padding. Weights are final routing coefficients:
    // no top-k selection, renormalization or additional routed scaling inside.
    // Duplicate experts are legal; all nonmasked routed contributions compute.
    MoeStats forward(int m, int topk, const float* x, const int32_t* ids,
                     const float* routing_weights, float* output) const;
    size_t packed_bytes() const;
    // Per-shard projections: N,K,value offset,scale offset,destination,
    // destination element offset,destination row stride. One expert, no expansion.
    std::vector<int64_t> packed_layout() const;
    void copy_expert_packed(int expert, uint8_t* output, size_t bytes) const;
    void copy_expert_packed_npu(int expert, uint8_t* output, size_t bytes) const;
    // Direct sglang 1C2V grouped_gemm_mxfp4 NZ C0=16 slot export:
    // [w13_packed (H*I), w13_scales (H*I/16), w2_packed (H*I/2), w2_scales (H*I/32)].
    std::vector<int64_t> grouped_packed_layout() const;
    void copy_expert_packed_grouped_npu(int expert, uint8_t* output, size_t bytes) const;
private:
    void export_expert(int expert, uint8_t* output, size_t bytes, bool npu_layout) const;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace mxfp4
