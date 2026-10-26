#include "mxfp4_moe_torch.h"
#include <torch/library.h>

#ifdef WITH_NPU
#include <acl/acl_rt.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <arm_neon.h>
#include <cstdio>

namespace {
struct Pinned {
    void* data = nullptr;
    size_t size = 0;
    ~Pinned() { if (data) aclrtFreeHost(data); }
    void allocate(size_t bytes) {
        size = bytes;
        TORCH_CHECK(aclrtMallocHost(&data, std::max<size_t>(bytes, 1)) == ACL_SUCCESS, "MXFP4 pinned allocation failed");
    }
};

struct MXFP4MoEContext : torch::CustomClassHolder {
    c10::intrusive_ptr<MXFP4MoEHandle> handle;
    Pinned input, ids, weights, output;
    std::vector<float> input_float;
    int m, h, topk;
    at::ScalarType dtype;
    MXFP4MoEContext(c10::intrusive_ptr<MXFP4MoEHandle> engine, int64_t rows, int64_t k, int64_t dtype_code)
        : handle(std::move(engine)) {
        TORCH_CHECK(rows >= 0 && rows <= std::numeric_limits<int>::max() && k > 0 && k <= std::numeric_limits<int>::max(), "invalid MXFP4 context shape");
        TORCH_CHECK(dtype_code >= 0 && dtype_code <= 2, "MXFP4 context dtype: 0=fp16, 1=bf16, 2=fp32");
        m = int(rows); topk = int(k); h = handle->engine->config().hidden;
        dtype = dtype_code == 0 ? at::kHalf : dtype_code == 1 ? at::kBFloat16 : at::kFloat;
        input.allocate(size_t(m) * h * (dtype_code == 2 ? 4 : 2));
        ids.allocate(size_t(m) * topk * 4); weights.allocate(size_t(m) * topk * 4);
        output.allocate(size_t(m) * h * 4);
        input_float.resize(size_t(m) * h);
    }
};

void compute_callback(void* pointer) noexcept {
    auto& ctx = *static_cast<MXFP4MoEContext*>(pointer);
    try {
        const float* input;
        if (ctx.dtype == at::kFloat) input = static_cast<const float*>(ctx.input.data);
        else {
            const auto* raw = static_cast<const uint16_t*>(ctx.input.data);
            for (size_t j = 0; j < size_t(ctx.m) * ctx.h; j += 4) {
                auto value = ctx.dtype == at::kBFloat16
                    ? vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(raw + j), 16))
                    : vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(raw + j)));
                vst1q_f32(ctx.input_float.data() + j, value);
            }
            input = ctx.input_float.data();
        }
        ctx.handle->engine->forward(ctx.m, ctx.topk, input, static_cast<const int32_t*>(ctx.ids.data),
                                    static_cast<const float*>(ctx.weights.data), static_cast<float*>(ctx.output.data));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "MXFP4 MoE callback failed: %s\n", e.what());
        std::terminate();  // Never propagate an exception across the CANN C callback ABI.
    }
}

void forward_out(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& weights,
                 const c10::intrusive_ptr<MXFP4MoEContext>& ctx, at::Tensor& out) {
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1 && x.is_contiguous() &&
                x.dim() == 2 && x.size(0) == ctx->m && x.size(1) == ctx->h && x.scalar_type() == ctx->dtype,
                "invalid MXFP4 NPU input/context");
    TORCH_CHECK(ids.device() == x.device() && ids.is_contiguous() && ids.scalar_type() == at::kInt &&
                ids.dim() == 2 && ids.size(0) == ctx->m && ids.size(1) == ctx->topk,
                "invalid MXFP4 NPU route ids");
    TORCH_CHECK(weights.device() == x.device() && weights.is_contiguous() && weights.scalar_type() == at::kFloat && weights.sizes() == ids.sizes(),
                "invalid MXFP4 NPU routing weights");
    TORCH_CHECK(out.device() == x.device() && out.is_contiguous() && out.scalar_type() == at::kFloat && out.sizes() == x.sizes(),
                "MXFP4 NPU output must be contiguous FP32 [M,H]");
    if (!ctx->m) return;
    const auto stream = c10_npu::getCurrentNPUStream(x.get_device()).stream();
    for (const auto& pair : {std::make_pair(&ctx->input, &x), std::make_pair(&ctx->ids, &ids), std::make_pair(&ctx->weights, &weights)})
        TORCH_CHECK(aclrtMemcpyAsync(pair.first->data, pair.first->size, pair.second->const_data_ptr(), pair.second->nbytes(),
                                    ACL_MEMCPY_DEVICE_TO_HOST, stream) == ACL_SUCCESS, "MXFP4 D2H copy failed");
    TORCH_CHECK(aclrtLaunchCallback(compute_callback, ctx.get(), ACL_CALLBACK_BLOCK, stream) == ACL_SUCCESS, "MXFP4 callback launch failed");
    TORCH_CHECK(aclrtMemcpyAsync(out.mutable_data_ptr(), out.nbytes(), ctx->output.data, ctx->output.size,
                                ACL_MEMCPY_HOST_TO_DEVICE, stream) == ACL_SUCCESS, "MXFP4 H2D copy failed");
}
}  // namespace

void register_mxfp4_moe_npu(torch::Library& m) {
    m.class_<MXFP4MoEContext>("MXFP4MoEContext")
        .def(torch::init<c10::intrusive_ptr<MXFP4MoEHandle>, int64_t, int64_t, int64_t>());
    m.def("mxfp4_moe_npu_out(Tensor x, Tensor ids, Tensor weights, __torch__.torch.classes.nanovllm.MXFP4MoEContext context, Tensor(a!) out) -> ()");
    static torch::Library device_impl(torch::Library::IMPL, "nanovllm", c10::DispatchKey::PrivateUse1, __FILE__, __LINE__);
    device_impl.impl("mxfp4_moe_npu_out", &forward_out);
}
#endif
