#pragma once
#include <cstdint>
#include <memory>
#include <vector>
namespace native_jit {
class Kernel;
}
namespace mxfp4_prefill {
enum class Stage : uint64_t { Gather, Activate, Scatter, ScatterFp16 };
std::shared_ptr<native_jit::Kernel> make_decode_entry(const std::vector<int64_t> &layout,
                                               uint32_t workers);
native_jit::Kernel &route_entry(Stage stage, int64_t width, int64_t topk, uint32_t workers);
} // namespace mxfp4_prefill
extern "C" void dsv41_mxfp4_gather_launch(void *stream, uint32_t blocks, uint8_t *x, uint8_t *order,
                                          uint8_t *out, int64_t first, int64_t rows, int64_t hidden,
                                          int64_t topk);
extern "C" void dsv41_mxfp4_activate_launch(void *stream, uint32_t blocks, uint8_t *gu,
                                            uint8_t *out, int64_t rows, int64_t inter, float limit);
extern "C" void dsv41_mxfp4_scatter_launch(void *stream, uint32_t blocks, uint8_t *x,
                                           uint8_t *order, uint8_t *weights, uint8_t *out,
                                           int64_t first, int64_t rows, int64_t hidden,
                                           int64_t topk);
extern "C" void dsv41_mxfp4_scatter_fp16_launch(void *stream, uint32_t blocks, uint8_t *x,
                                                uint8_t *order, uint8_t *weights, uint8_t *out,
                                                int64_t first, int64_t rows, int64_t hidden,
                                                int64_t topk);
