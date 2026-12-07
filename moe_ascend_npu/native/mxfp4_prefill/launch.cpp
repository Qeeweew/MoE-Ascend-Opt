#include "launch.h"
#include "format.h"
#include "actual_entry.h"
namespace mxfp4_prefill {
std::shared_ptr<native_jit::Kernel> make_decode_entry(const std::vector<int64_t> &layout,
                                               uint32_t workers) {
    // A CPU-validated actual layout. DeepJIT quotes each complete argv value.
    std::string definition = "-DMXFP4_PREFILL_LAYOUT={", separator;
    for (size_t i = 0; i < layout.size(); i += 7) {
        definition += separator + "{";
        for (size_t j = 0; j < 7; ++j)
            definition += (j ? "," : "") + std::to_string(layout[i + j]);
        definition += "}";
        separator = ",";
    }
    definition += "}";
    // Preserve this component's existing compiler auto-sync policy.
    return std::make_shared<native_jit::Kernel>(
        "mxfp4_decode", "mxfp4_prefill/mxfp4_prefill.asc",
        std::vector<std::string>{"-DMXFP4_PREFILL_DECODE=1", definition,
                                 "-DMXFP4_PREFILL_WORKERS=" + std::to_string(workers)},
        workers);
}
native_jit::Kernel &route_entry(Stage stage, int64_t width, int64_t topk, uint32_t workers) {
    static thread_local native_jit::ActualEntries<4> entries;
    return entries.get({uint64_t(stage), uint64_t(width), uint64_t(topk), workers}, [&] {
        const char *name = stage == Stage::Gather        ? "gather"
                           : stage == Stage::Activate    ? "activate"
                           : stage == Stage::ScatterFp16 ? "scatter_fp16"
                                                         : "scatter";
        const char *flag = stage == Stage::Gather     ? "GATHER"
                           : stage == Stage::Activate ? "ACTIVATE"
                                                      : "SCATTER";
        std::vector<std::string> defs{std::string("-DMXFP4_PREFILL_") + flag + "=1",
                                      "-DMXFP4_PREFILL_WIDTH=" + std::to_string(width),
                                      "-DMXFP4_PREFILL_TOP_K=" + std::to_string(topk),
                                      "-DMXFP4_PREFILL_WORKERS=" + std::to_string(workers)};
        if (stage == Stage::ScatterFp16)
            defs.emplace_back("-DMXFP4_PREFILL_SCATTER_FP16=1");
        return std::make_unique<native_jit::Kernel>(
            (std::string("mxfp4_") + name).c_str(), "mxfp4_prefill/mxfp4_prefill.asc",
            std::move(defs), workers);
    });
}
} // namespace mxfp4_prefill
using mxfp4_prefill::route_entry;
using mxfp4_prefill::Stage;
extern "C" void dsv41_mxfp4_gather_launch(void *stream, uint32_t blocks, uint8_t *x, uint8_t *order,
                                          uint8_t *out, int64_t first, int64_t rows, int64_t hidden,
                                          int64_t topk) {
    route_entry(Stage::Gather, hidden, topk, blocks)
        .launch_persistent(stream, uint64_t(rows) * ((hidden + mxfp4_prefill::kRowCapacityElements - 1) /
            mxfp4_prefill::kRowCapacityElements), x, order, out, first, rows);
}
extern "C" void dsv41_mxfp4_activate_launch(void *stream, uint32_t blocks, uint8_t *gu,
                                            uint8_t *out, int64_t rows, int64_t inter,
                                            float limit) {
    route_entry(Stage::Activate, inter, 0, blocks).launch_persistent(stream, uint64_t(rows) * ((inter + mxfp4_prefill::kActivationCapacityElements - 1) /
            mxfp4_prefill::kActivationCapacityElements), gu, out, rows, limit);
}
extern "C" void dsv41_mxfp4_scatter_launch(void *stream, uint32_t blocks, uint8_t *x,
                                           uint8_t *order, uint8_t *weights, uint8_t *out,
                                           int64_t first, int64_t rows, int64_t hidden,
                                           int64_t topk) {
    route_entry(Stage::Scatter, hidden, topk, blocks)
        .launch_persistent(stream, uint64_t(rows) * ((hidden + mxfp4_prefill::kRowCapacityElements - 1) /
            mxfp4_prefill::kRowCapacityElements), x, order, weights, out, first, rows);
}
extern "C" void dsv41_mxfp4_scatter_fp16_launch(void *stream, uint32_t blocks, uint8_t *x,
                                                uint8_t *order, uint8_t *weights, uint8_t *out,
                                                int64_t first, int64_t rows, int64_t hidden,
                                                int64_t topk) {
    route_entry(Stage::ScatterFp16, hidden, topk, blocks)
        .launch_persistent(stream, uint64_t(rows) * ((hidden + mxfp4_prefill::kRowCapacityElements - 1) /
            mxfp4_prefill::kRowCapacityElements), x, order, weights, out, first, rows);
}
