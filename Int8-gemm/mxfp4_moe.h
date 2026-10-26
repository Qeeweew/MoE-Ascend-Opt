#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace mxfp4 {

struct MoeConfig {
    int experts, hidden, intermediate;
    int tp_rank = 0, tp_size = 1;
    // Empty: split the first four NUMA nodes across model TP ranks.
    std::vector<int> nodes;
    // 0: 20 workers/node, shared between colocated ranks when TP > node count.
    int threads_per_node = 0;
    float swiglu_limit = 10.f;
    bool bf16_handoff = true;
};

struct MoeStats {
    double elapsed_ms = 0;
    size_t streamed_weight_bytes = 0;  // Once per active expert, all three projections.
    int active_experts = 0, routes = 0, nodes = 0, active_threads = 0;
};

// One model-TP rank. Intermediate rows/columns are already TP-sharded on load.
// Each rank further shards intermediate groups over its local NUMA nodes.
// forward returns the FP32 rank partial; the caller performs the model TP sum.
class MoE {
public:
    explicit MoE(MoeConfig config);
    ~MoE();
    MoE(const MoE&) = delete;
    MoE& operator=(const MoE&) = delete;
    const MoeConfig& config() const;
    int local_intermediate() const;
    void load_expert(int expert, const uint8_t* w1, const uint8_t* s1,
                     const uint8_t* w3, const uint8_t* s3,
                     const uint8_t* w2, const uint8_t* s2);
    // ids [M,topk], -1 masks padding. Weights are final routing coefficients:
    // no top-k selection, renormalization or additional routed scaling inside.
    // Duplicate experts are legal; all nonmasked routed contributions compute.
    MoeStats forward(int m, int topk, const float* x, const int32_t* ids,
                     const float* routing_weights, float* output) const;
    size_t packed_bytes() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace mxfp4
