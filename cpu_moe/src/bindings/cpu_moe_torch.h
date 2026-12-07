#pragma once
#include "moe_types.h"
#include <ATen/ATen.h>
#include <torch/custom_class.h>
#include <limits>

struct RoutedMoEHandle : torch::CustomClassHolder {
    virtual const cpu_moe::MoeConfig& config() const = 0;
    virtual cpu_moe::MoeStats run(int rows, int topk, const float* x, const int32_t* ids,
                                  const float* weights, float* out) const = 0;
};

template<class Engine, int GroupScaleDivisor, int RowMetadataBytes>
struct CpuMoEHandle : RoutedMoEHandle {
    std::unique_ptr<Engine> engine;
    CpuMoEHandle(int64_t experts, int64_t hidden, int64_t intermediate,
                   int64_t tp_size, std::vector<int64_t> nodes,
                   int64_t threads, double limit, bool bf16 = true,
                   bool gate_up_interleaved = true, bool mid_sign_folded = true,
                   int64_t mid_hadamard = 32) {
        for (auto v : {experts, hidden, intermediate, tp_size, threads})
            TORCH_CHECK(v >= 0 && v <= std::numeric_limits<int>::max(), "CPU MoE dimension/rank out of range");
        TORCH_CHECK(mid_hadamard == 32 || mid_hadamard == 128, "CPU MoE mid_hadamard must be 32 or 128");
        cpu_moe::MoeConfig config{int(experts), int(hidden), int(intermediate)};
        config.tp_size = int(tp_size);
        config.threads_per_node = int(threads); config.swiglu_limit = float(limit); config.bf16_handoff = bf16;
        config.gate_up_interleaved = gate_up_interleaved;
        config.mid_sign_folded = mid_sign_folded;
        config.mid_hadamard = int(mid_hadamard);
        for (auto n : nodes) {
            TORCH_CHECK(n >= 0 && n <= std::numeric_limits<int>::max(), "invalid CPU NUMA node");
            config.nodes.push_back(int(n));
        }
        engine = std::make_unique<Engine>(std::move(config));
    }
    const cpu_moe::MoeConfig& config() const override { return engine->config(); }
    cpu_moe::MoeStats run(int rows, int topk, const float* x, const int32_t* ids,
                          const float* weights, float* out) const override {
        return engine->forward(rows, topk, x, ids, weights, out);
    }
    std::vector<int64_t> packed_layout() const { return engine->packed_layout(); }
    void copy_expert_packed_npu(int64_t expert, const at::Tensor& output) const {
        TORCH_CHECK(expert >= 0 && expert < config().experts, "invalid CPU expert id");
        TORCH_CHECK(output.device().is_cpu() && output.scalar_type() == at::kByte &&
                    output.dim() == 1 && output.is_contiguous(), "packed output must be contiguous CPU uint8");
        engine->copy_expert_packed_npu(int(expert), output.mutable_data_ptr<uint8_t>(), output.numel());
    }
    static void byte_matrix(const at::Tensor& x, int rows, int cols) {
        TORCH_CHECK(x.device().is_cpu() && x.is_contiguous() && x.dim() == 2 &&
                    x.size(0) == rows && x.size(1) == cols &&
                    (x.scalar_type() == at::kByte || x.scalar_type() == at::kChar),
                    "CPU expert expects contiguous raw byte CPU [", rows, ",", cols, "]");
    }
    void load_expert(int64_t expert, const at::Tensor& w1, const at::Tensor& s1,
                      const at::Tensor& w3, const at::Tensor& s3,
                      const at::Tensor& w2, const at::Tensor& s2) {
        const int h = engine->config().hidden, i = engine->config().intermediate;
        byte_matrix(w1, i, h / 2); byte_matrix(w3, i, h / 2); byte_matrix(w2, h, i / 2);
        byte_matrix(s1, i, h / GroupScaleDivisor + RowMetadataBytes);
        byte_matrix(s3, i, h / GroupScaleDivisor + RowMetadataBytes);
        byte_matrix(s2, h, i / GroupScaleDivisor + RowMetadataBytes);
        TORCH_CHECK(expert >= 0 && expert < engine->config().experts, "invalid CPU expert id");
        auto ptr = [](const at::Tensor& t) { return reinterpret_cast<const uint8_t*>(t.const_data_ptr()); };
        engine->load_expert(int(expert), ptr(w1), ptr(s1), ptr(w3), ptr(s3), ptr(w2), ptr(s2));
    }
    at::Tensor forward(const at::Tensor& input, const at::Tensor& ids, const at::Tensor& weights) {
        TORCH_CHECK(input.device().is_cpu() && input.dim() == 2 && input.size(1) == engine->config().hidden &&
                    input.size(0) <= std::numeric_limits<int>::max() &&
                    (input.scalar_type() == at::kFloat || input.scalar_type() == at::kHalf || input.scalar_type() == at::kBFloat16),
                    "CPU MoE input must be CPU float/half/bfloat16 [M,H]");
        TORCH_CHECK(ids.device().is_cpu() && ids.is_contiguous() && ids.scalar_type() == at::kInt &&
                    ids.dim() == 2 && ids.size(0) == input.size(0) && ids.size(1) > 0 && ids.size(1) <= std::numeric_limits<int>::max(),
                    "CPU MoE ids must be contiguous CPU int32 [M,topk]");
        TORCH_CHECK(weights.device().is_cpu() && weights.is_contiguous() && weights.scalar_type() == at::kFloat && weights.sizes() == ids.sizes(),
                    "CPU MoE routing weights must be contiguous CPU FP32 [M,topk]");
        const auto x = input.to(at::kFloat).contiguous();
        auto out = at::empty(input.sizes(), input.options().dtype(at::kFloat));
        engine->forward(int(input.size(0)), int(ids.size(1)), x.const_data_ptr<float>(), ids.const_data_ptr<int32_t>(),
                         weights.const_data_ptr<float>(), out.mutable_data_ptr<float>());
        return out;
    }
    int64_t packed_bytes() const { return int64_t(engine->packed_bytes()); }
};
