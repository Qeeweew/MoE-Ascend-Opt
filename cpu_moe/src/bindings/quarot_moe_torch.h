#pragma once
#include "cpu_moe_torch.h"
#include "quarot_moe.h"
#include <optional>

struct QuaRotMoEHandle : CpuMoEHandle<quarot_g32::MoE, 32, 4> {
    QuaRotMoEHandle(int64_t experts, int64_t hidden, int64_t intermediate,
                    int64_t tp_size, std::vector<int64_t> nodes,
                    int64_t threads, double limit,
                    std::optional<bool> gate_up_interleaved = std::nullopt,
                    bool mid_sign_folded = true,
                    int64_t mid_hadamard = 32)
        : CpuMoEHandle<quarot_g32::MoE, 32, 4>(
              experts, hidden, intermediate, tp_size, std::move(nodes), threads, limit, true,
              gate_up_interleaved.value_or(intermediate % 256 == 0), mid_sign_folded, mid_hadamard) {}

    bool gate_up_interleaved() const { return engine->config().gate_up_interleaved; }
    bool mid_sign_folded() const { return engine->config().mid_sign_folded; }
    int64_t mid_hadamard() const { return engine->config().mid_hadamard; }

    void load_expert(int64_t expert, const at::Tensor& w1, const at::Tensor& s1,
                     const at::Tensor& w3, const at::Tensor& s3,
                     const at::Tensor& w2, const at::Tensor& s2) {
        CpuMoEHandle::load_expert(expert, w1, s1, w3, s3, w2, s2);
    }
    at::Tensor forward(const at::Tensor& input, const at::Tensor& ids, const at::Tensor& weights) {
        return CpuMoEHandle::forward(input, ids, weights);
    }
    std::vector<int64_t> packed_layout() const { return CpuMoEHandle::packed_layout(); }
    void copy_expert_packed_npu(int64_t expert, const at::Tensor& output) const {
        CpuMoEHandle::copy_expert_packed_npu(expert, output);
    }
    int64_t packed_bytes() const { return CpuMoEHandle::packed_bytes(); }
};
