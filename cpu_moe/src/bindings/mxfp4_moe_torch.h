#pragma once
#include "cpu_moe_torch.h"
#include "mxfp4_moe.h"

struct MXFP4MoEHandle : CpuMoEHandle<mxfp4::MoE, 32, 0> {
    using CpuMoEHandle::CpuMoEHandle;
    void load_expert(int64_t expert, const at::Tensor& w1, const at::Tensor& s1,
                     const at::Tensor& w3, const at::Tensor& s3,
                     const at::Tensor& w2, const at::Tensor& s2) {
        CpuMoEHandle::load_expert(expert, w1, s1, w3, s3, w2, s2);
    }
    at::Tensor forward(const at::Tensor& input, const at::Tensor& ids, const at::Tensor& weights) {
        return CpuMoEHandle::forward(input, ids, weights);
    }
    int64_t packed_bytes() const { return CpuMoEHandle::packed_bytes(); }
    std::vector<int64_t> packed_layout() const { return engine->packed_layout(); }
    int64_t packed_npu_abi() const { return 4; }
    void copy_expert_packed(int64_t expert, const at::Tensor& output) const {
        TORCH_CHECK(expert >= 0 && expert < engine->config().experts, "invalid MXFP4 expert id");
        TORCH_CHECK(output.device().is_cpu() && output.scalar_type() == at::kByte &&
                    output.dim() == 1 && output.is_contiguous(), "packed output must be contiguous CPU uint8");
        engine->copy_expert_packed(int(expert), output.mutable_data_ptr<uint8_t>(), output.numel());
    }
    void copy_expert_packed_npu(int64_t expert, const at::Tensor& output) const {
        CpuMoEHandle::copy_expert_packed_npu(expert, output);
    }
    std::vector<int64_t> grouped_packed_layout() const { return engine->grouped_packed_layout(); }
    void copy_expert_packed_grouped_npu(int64_t expert, const at::Tensor& output) const {
        TORCH_CHECK(expert >= 0 && expert < engine->config().experts, "invalid MXFP4 expert id");
        TORCH_CHECK(output.device().is_cpu() && output.scalar_type() == at::kByte &&
                    output.dim() == 1 && output.is_contiguous(),
                    "grouped packed output must be contiguous CPU uint8");
        engine->copy_expert_packed_grouped_npu(
            int(expert), output.mutable_data_ptr<uint8_t>(), size_t(output.numel()));
    }
};
