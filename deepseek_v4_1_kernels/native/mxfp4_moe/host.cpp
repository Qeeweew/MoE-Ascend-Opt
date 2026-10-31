#include "launch.h"
#include "config.h"
#include "acl/acl.h"

// The FFI is deliberately independent of the production Torch dispatcher. A
// prepared Python binding supplies stable pointers and the current NPU stream.
extern "C" uint32_t dsv41_native_mxfp4_auto_vector() { return 0; }
extern "C" uint32_t dsv41_native_mxfp4_features()
{
    // Bits 0 and 2 are reserved for retired experiments in frozen libraries.
    return (DSV41_NATIVE_WIDE_PANEL << 1) | (DSV41_NATIVE_AUTO_BN256 << 3);
}

extern "C" int dsv41_native_mxfp4_cores(int device, uint32_t *cube, uint32_t *vector)
{
    int64_t value = 0;
    auto error = aclrtGetDeviceInfo(device, ACL_DEV_ATTR_CUBE_CORE_NUM, &value);
    if (error != ACL_SUCCESS) return error;
    *cube = uint32_t(value);
    error = aclrtGetDeviceInfo(device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &value);
    if (error == ACL_SUCCESS) *vector = uint32_t(value);
    return error;
}

extern "C" void dsv41_native_mxfp4_gemm(void *stream, uint32_t blocks, uint32_t blockN,
    void *x, void *packed, void *scales, void *routing, void *out, void *workspace,
    int64_t capacity, uint32_t k, uint32_t n, uint32_t experts, uint32_t metadata, uint32_t blockM)
{
    dsv41::mxfp4::Launch(stream, blocks, blockN,
        {reinterpret_cast<uint64_t>(x), reinterpret_cast<uint64_t>(packed), reinterpret_cast<uint64_t>(scales),
         reinterpret_cast<uint64_t>(routing), reinterpret_cast<uint64_t>(out), reinterpret_cast<uint64_t>(workspace),
         capacity, k, n, experts, metadata, blockM, blockN == 0});
}

extern "C" void dsv41_native_mxfp4_swiglu(void *stream, uint32_t blocks, void *gateUp,
    void *routing, void *out, int64_t capacity, uint32_t intermediate, uint32_t metadata)
{
    dsv41::mxfp4::LaunchActivation(stream, blocks, static_cast<uint8_t *>(gateUp),
        static_cast<uint8_t *>(routing), static_cast<uint8_t *>(out), capacity, intermediate, metadata);
}
