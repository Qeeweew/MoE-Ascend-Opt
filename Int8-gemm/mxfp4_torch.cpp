#include "mxfp4_gemm.h"

#include <ATen/ATen.h>
#include <torch/custom_class.h>
#include <torch/library.h>
#include <limits>

namespace {
// Experimental GEMM entry point only. It does not change the existing Q4/Q8
// dispatch, offload policy or SGLang integration.
struct MXFP4Gemm : torch::CustomClassHolder {
    mxfp4::PackedWeights weights;

    MXFP4Gemm(at::Tensor values, at::Tensor scales) {
        for (const auto& tensor : {values, scales}) {
            TORCH_CHECK(tensor.device().is_cpu() && tensor.is_contiguous() && tensor.dim() == 2,
                        "MXFP4 weights/scales must be contiguous 2D CPU tensors");
            TORCH_CHECK(tensor.scalar_type() == at::kByte || tensor.scalar_type() == at::kChar,
                        "MXFP4 weights/scales must contain raw uint8/int8 bytes; view E8M0 as uint8");
        }
        TORCH_CHECK(values.size(0) <= std::numeric_limits<int>::max() &&
                    values.size(1) <= std::numeric_limits<int>::max() / 2,
                    "MXFP4 weight dimensions exceed int range");
        const int n = int(values.size(0)), k = int(values.size(1) * 2);
        TORCH_CHECK(scales.size(0) == n && k > 0 && k % 32 == 0 && scales.size(1) == k / 32,
                    "MXFP4 expects weights [N,K/2] and scales [N,K/32], K divisible by 32");
        weights = mxfp4::pack_weights(n, k,
            reinterpret_cast<const uint8_t*>(values.const_data_ptr()),
            reinterpret_cast<const uint8_t*>(scales.const_data_ptr()));
    }

    at::Tensor forward(const at::Tensor& input) const {
        TORCH_CHECK(input.device().is_cpu() && input.scalar_type() == at::kFloat && input.dim() == 2,
                    "MXFP4 GEMM input must be FP32 CPU [M,K]");
        TORCH_CHECK(input.size(1) == weights.k && input.size(0) <= std::numeric_limits<int>::max(),
                    "MXFP4 GEMM input dimensions mismatch");
        const auto a = input.contiguous();
        const auto packed = mxfp4::quantize_activations(int(a.size(0)), weights.k, a.const_data_ptr<float>(), weights.k);
        auto output = at::empty({a.size(0), weights.n}, a.options());
        mxfp4::gemm(packed, weights, output.mutable_data_ptr<float>(), weights.n);
        return output;
    }
};
}  // namespace

TORCH_LIBRARY_FRAGMENT(nanovllm, m) {
    m.class_<MXFP4Gemm>("MXFP4Gemm")
        .def(torch::init<at::Tensor, at::Tensor>())
        .def("forward", &MXFP4Gemm::forward);
}
