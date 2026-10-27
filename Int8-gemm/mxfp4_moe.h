#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace mxfp4 {

struct MoeConfig {
    int experts, hidden, intermediate;
    // CPU-internal TP: all shards execute in this process and reduce on CPU.
    int tp_size = 4;
    // Empty: use the first tp_size NUMA nodes. Explicit nodes define the shards.
    std::vector<int> nodes;
    // 0: 20 workers per NUMA shard, limited by the shared thread pool size.
    int threads_per_node = 0;
    float swiglu_limit = 10.f;
    bool bf16_handoff = true;
};

struct MoeStats {
    double elapsed_ms = 0;
    size_t streamed_weight_bytes = 0;  // Once per active expert, all three projections.
    int active_experts = 0, routes = 0, nodes = 0, active_threads = 0;
};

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
private:
    void export_expert(int expert, uint8_t* output, size_t bytes, bool npu_layout) const;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace mxfp4
