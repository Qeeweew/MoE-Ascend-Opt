#include "launch.h"
#include "jit.h"
#include <array>
#include <stdexcept>
#include "torch.h"
#include <map>
#include <memory>
namespace {
// Grouped row scheduling, vector N/K ownership and decode buffering differ
// across these bounded storage plans. Stable weights and selected workers
// compile from actual bindings; routing contents and effective rows remain live.
struct TileCapacity {
    int rows, columns;
};
constexpr std::array<TileCapacity, 9> kCapacities{{{16, 64},
                                                   {16, 128},
                                                   {16, 256},
                                                   {128, 64},
                                                   {128, 128},
                                                   {128, 192},
                                                   {128, 256},
                                                   {256, 64},
                                                   {256, 128}}};
using Key = std::array<int, 9>; // BM, BN, encoding, K, N, packed K, step K, experts, workers

native_jit::Kernel &entry(const quant_gmm::Arguments &args) {
    static thread_local std::map<Key, std::unique_ptr<native_jit::Kernel>> entries;
    static thread_local Key last_key{};
    static thread_local native_jit::Kernel *last = nullptr;
    const auto &shape = args.config;
    const auto encoding = static_cast<int>(args.encoding);
    const Key key{args.tile_rows, args.tile_columns, encoding,     shape.k,   shape.n,
                  shape.packed_k, shape.step_k,      args.experts, args.cores};
    if (last && key == last_key)
        return *last;
    auto &kernel = entries[key];
    if (!kernel) {
        const auto tag = "quant_gmm_m" + std::to_string(args.tile_rows) + "_n" +
                         std::to_string(args.tile_columns) + "_encoding" +
                         std::to_string(encoding) + "_k" + std::to_string(shape.k) + "_columns" +
                         std::to_string(shape.n) + "_pk" + std::to_string(shape.packed_k) +
                         "_step" + std::to_string(shape.step_k) + "_experts" +
                         std::to_string(args.experts) + "_w" + std::to_string(args.cores);
        kernel = std::make_unique<native_jit::Kernel>(
            tag.c_str(), "quant_grouped_gemm/grouped_gemm.asc",
            std::vector<std::string>{"--cce-auto-sync=off",
                                     "-DQUANT_GMM_BM=" + std::to_string(args.tile_rows),
                                     "-DQUANT_GMM_BN=" + std::to_string(args.tile_columns),
                                     "-DQUANT_GMM_ENCODING=" + std::to_string(encoding),
                                     "-DQUANT_GMM_K=" + std::to_string(shape.k),
                                     "-DQUANT_GMM_N=" + std::to_string(shape.n),
                                     "-DQUANT_GMM_PACKED_K=" + std::to_string(shape.packed_k),
                                     "-DQUANT_GMM_STEP_K=" + std::to_string(shape.step_k),
                                     "-DQUANT_GMM_EXPERTS=" + std::to_string(args.experts),
                                     "-DQUANT_GMM_WORKERS=" + std::to_string(args.cores)},
            args.cores);
    }
    last_key = key;
    last = kernel.get();
    return *last;
}
} // namespace
extern "C" void dsv41_quant_gmm_launch(const quant_gmm::Arguments &args) {
    bool supported = false;
    for (const auto &capacity : kCapacities)
        supported |= capacity.rows == args.tile_rows && capacity.columns == args.tile_columns;
    if (!supported)
        throw std::invalid_argument("unsupported grouped GEMM storage plan");
    entry(args).launch_persistent(args.stream, args.activation, args.packed, args.scales,
                                  args.routing, args.output, args.workspace);
}

TORCH_LIBRARY_FRAGMENT(dsv41, m) {
    m.def("precompile_quant_grouped_gemm(int k, int n, int experts, int block_m, str encoding, "
          "int workers=0) -> ()",
          [](int64_t k, int64_t n, int64_t experts, int64_t block_m, const std::string &encoding,
             int64_t workers) {
              using namespace quant_gmm;
              TORCH_CHECK_VALUE(k > 0 && k <= INT32_MAX && n > 0 && n <= INT32_MAX && experts > 0 &&
                                    experts <= INT32_MAX,
                                "invalid grouped GEMM weight geometry");
              const auto plan = geometry(int(k), int(n), int(block_m));
              TORCH_CHECK_VALUE(plan[K] > 0, "invalid grouped GEMM storage plan");
              WeightEncoding format;
              if (encoding == "int4")
                  format = WeightEncoding::Int4Fp16;
              else if (encoding == "mxfp4")
                  format = WeightEncoding::Mxfp4Byte;
              else {
                  TORCH_CHECK_VALUE(encoding == "mxfp4_fp16" && Mxfp4Fp16Scales,
                                    "unsupported grouped GEMM encoding");
                  format = WeightEncoding::Mxfp4Fp16;
              }
              const auto capacity = native_host::core_count(c10_npu::current_device(), true);
              if (!workers)
                  workers = capacity;
              TORCH_CHECK_VALUE(workers > 0 && workers <= capacity,
                                "invalid grouped GEMM worker plan");
              Arguments args{};
              args.cores = int(workers);
              args.experts = int(experts);
              args.tile_rows = int(plan[BM]);
              args.tile_columns = int(plan[BN]);
              args.config = {int(k), int(n), int(plan[PANEL_K]), int(plan[STEP_K]),
                             int(k / plan[STEP_K])};
              args.encoding = format;
              entry(args).prepare();
          });
}
