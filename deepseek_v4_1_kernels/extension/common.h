#pragma once
#include <ATen/ATen.h>
#include <torch/custom_class.h>
#include <torch/library.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>

namespace dsv41 {
inline void acl_check(aclError code, const char *operation) {
    TORCH_CHECK(code == ACL_SUCCESS, operation, " failed: ACL ", code);
}
inline void record(const at::Tensor &tensor, const c10_npu::NPUStream &stream) {
    if (tensor.device().type() == c10::DeviceType::PrivateUse1 && tensor.numel()) {
        c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), stream);
        // The allocator erases only on the allocation stream. Keep every
        // foreign-stream use, including HCCL's independent records.
        if (stream == c10_npu::getCurrentNPUStream(tensor.device().index()))
            c10_npu::NPUCachingAllocator::eraseStream(tensor.storage().data_ptr(), stream);
    }
}
void register_native(torch::Library &);
void register_host_memory(torch::Library &);
#ifdef DSV41_MXFP4_WEIGHT
void register_mxfp4_weight(torch::Library &);
#endif
#ifdef DSV41_MXFP4_ROUTES
void register_routes(torch::Library &);
#endif
#ifdef DSV41_MXFP4_METADATA
void register_mxfp4_metadata(torch::Library &);
#endif
#ifdef DSV41_MXFP4_PREFILL
void register_prefill(torch::Library &);
#endif
} // namespace dsv41
