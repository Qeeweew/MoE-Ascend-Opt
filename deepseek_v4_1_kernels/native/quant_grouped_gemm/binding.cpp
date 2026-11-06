#include "torch.h"
#include "tiling.h"

extern "C" int rtGetL2CacheOffset(uint32_t device, uint64_t *offset);

#define DECLARE(B, N) extern "C" void dsv41_quant_gmm_bm##B##_bn##N(const dsv41::gmm::Arguments &)
DECLARE(16, 64); DECLARE(16, 128); DECLARE(16, 256);
DECLARE(128, 64); DECLARE(128, 128); DECLARE(128, 192); DECLARE(128, 256);
DECLARE(256, 64); DECLARE(256, 128);
#undef DECLARE

namespace dsv41 {
namespace {
using namespace gmm;
std::vector<Geometry> geometries(int64_t k, int64_t n, int64_t bm = 0) {
    TORCH_CHECK_VALUE(k > 0 && k <= INT32_MAX && n > 0 && n <= INT32_MAX,
                      "positive INT32 K/N required");
    std::vector<Geometry> result;
    for (int v : {16, 128, 256}) {
        if (bm && bm != v)
            continue;
        const auto g = geometry(k, n, v);
        TORCH_CHECK_VALUE(g[K], "K group32 / N block64 geometry required");
        result.push_back(g);
    }
    TORCH_CHECK_VALUE(!result.empty(), "BM must be 0 (automatic), 16, 128 or 256");
    return result;
}
std::vector<int64_t> values(const Geometry &g) { return {g.values, g.values + Fields}; }
std::vector<int64_t> geometry_config(int64_t k, int64_t n, int64_t bm) {
    return values(geometries(k, n, bm)[0]);
}
int64_t select(const std::vector<Geometry> &gs, int64_t rows, double mean, int64_t bound,
               int64_t cores) {
    TORCH_CHECK_VALUE(std::isfinite(mean) && mean >= 0 && bound >= 0 && bound <= rows && cores > 0,
                      "valid host-known expert row bounds required");
    if (gs.size() == 1)
        return 0;
    auto index = [&](int bm) {
        for (size_t i = 0; i < gs.size(); ++i)
            if (gs[i][BM] == bm)
                return int64_t(i);
        TORCH_CHECK(false, "complete native grouped GEMM tiling required");
    };
    mean = std::min(mean, double(bound));
    if (mean < 128) {
        const auto &compact = gs[index(128)];
        if (bound > 16 && (compact[BM] * compact[BN] == 32768 || mean >= 32))
            return index(128);
        return index(16);
    }
    const auto active =
        std::max(1.0, std::min(double(rows), std::ceil(rows / std::max(1.0, mean))));
    auto work = [&](const Geometry &g) {
        const auto tiles = active * std::ceil(mean / g[BM]) * (g[N] / g[BN]);
        const auto cube = double(g[BM] * g[BN] * g[K]) / 4096;
        const auto operands = double(g[K] * (g[BM] + g[BN])) / 64;
        const auto orientation = active <= cores || 2 * g[K] > g[N] ? g[BM] : g[BN];
        return std::make_pair(std::ceil(tiles / cores) * std::max(cube, operands), -orientation);
    };
    return work(gs[index(128)]) <= work(gs[index(256)]) ? index(128) : index(256);
}
int64_t select_config(int64_t k, int64_t n, int64_t rows, double mean, int64_t bound,
                      int64_t cores) {
    const auto gs = geometries(k, n);
    return gs[select(gs, rows, mean, bound, cores)][BM];
}
int64_t gemm_cores(int64_t device) {
    c10_npu::NPUGuard guard(at::Device(c10::DeviceType::PrivateUse1, device));
    const auto cores = core_count(device, true);
    const char *soc = aclrtGetSocName();
    TORCH_CHECK(soc && std::string(soc).find("Ascend910B") == 0 && core_count(device) == 2 * cores,
                "native quantized GEMM requires Ascend 910B mixed cores");
    return cores;
}
uint64_t output_alias(int device) {
    thread_local std::unordered_map<int, uint64_t> aliases;
    auto found = aliases.find(device);
    if (found == aliases.end()) {
        uint64_t alias = 0;
        const auto status = rtGetL2CacheOffset(device, &alias);
        TORCH_CHECK(status == 0 && alias, "910B L2 bypass alias unavailable: ", status);
        found = aliases.emplace(device, alias).first;
    }
    return found->second;
}
void run(const at::Tensor &x, const at::Tensor &packed, const at::Tensor &scales,
         const at::Tensor &routing, const at::Tensor &out, const at::Tensor &workspace,
         int64_t bm, bool int4) {
    TORCH_CHECK_VALUE(x.dim() == 2 && out.dim() == 2 && packed.dim() == 2 &&
                      packed.size(0) > 0 && packed.size(0) <= INT32_MAX,
                      "matrix inputs and positive expert count required");
    const auto g = geometries(x.size(1), out.size(1), bm)[0];
    const auto rows = x.size(0), experts = packed.size(0);
    const auto device = x.device();
    check(x, at::kHalf, device, {rows, g[K]});
    check(packed, at::kInt, device, {experts, g[K] * g[N] / 8});
    if (int4) {
        TORCH_CHECK_VALUE(scales.scalar_type() == at::kHalf, "INT4 requires FP16 scales");
    } else {
        TORCH_CHECK_VALUE(scales.scalar_type() != at::kHalf || Mxfp4Fp16Scales,
                          "MXFP4 FP16 scales are disabled; use byte scales or rebuild with "
                          "--enable-mxfp4-fp16-scales for reference comparisons");
        TORCH_CHECK_VALUE(scales.scalar_type() == at::kByte ||
                          (Mxfp4Fp16Scales && scales.scalar_type() == at::kHalf),
                          "MXFP4 requires preprocessed uint8 scales");
    }
    check(scales, scales.scalar_type(), device, {experts, g[K] * g[N] / 32});
    check(out, at::kHalf, device, {rows, g[N]});
    check(routing, at::kLong, device);
    TORCH_CHECK_VALUE(routing.dim() == 1 && routing.numel() >= 4 + 4 * experts,
                      "compact metadata capacity must cover all experts");
    c10_npu::NPUGuard guard(device);
    const auto cores = gemm_cores(device.index());
    check(workspace, at::kHalf, device);
    const int64_t count = cores * 2 * g[STEP_K] * g[BN];
    TORCH_CHECK_VALUE(workspace.numel() >= count, "workspace needs ", count, " FP16 elements");
    disjoint({out, workspace}, {x, packed, scales, routing});
    auto stream = c10_npu::getCurrentNPUStream(device.index());
    for (const auto &t : {x, packed, scales, routing, out, workspace}) record(t, stream);
    const auto alias = g[BM] >= 128 ? output_alias(device.index()) : 0;
    Arguments args{};
    args.stream = stream.stream();
    args.cores = cores;
    args.experts = experts;
    args.a = ptr(x); args.p = ptr(packed); args.s = ptr(scales); args.r = ptr(routing);
    args.c = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(out.data_ptr()) + alias);
    args.w = ptr(workspace);
    args.config = {int(g[K]), int(g[N]), int(g[PANEL_K]), int(g[STEP_K]),
                   int(g[K] / g[STEP_K])};
    args.encoding = int4 ? WeightEncoding::Int4Fp16
                        : scales.scalar_type() == at::kByte ? WeightEncoding::Mxfp4Byte
                                                           : WeightEncoding::Mxfp4Fp16;
#define CASE(B, N) case B * 1024 + N: return dsv41_quant_gmm_bm##B##_bn##N(args)
    switch (g[BM] * 1024 + g[BN]) {
        CASE(16, 64); CASE(16, 128); CASE(16, 256);
        CASE(128, 64); CASE(128, 128); CASE(128, 192); CASE(128, 256);
        CASE(256, 64); CASE(256, 128);
    }
#undef CASE
}
} // namespace
TORCH_LIBRARY_FRAGMENT(dsv41, m) {
    m.def("quant_gmm_mxfp4_fp16_scales() -> bool", [] { return Mxfp4Fp16Scales; });
    m.def("quant_gmm_geometry(int k, int n, int bm) -> int[]", &geometry_config);
    m.def("quant_gmm_select(int k, int n, int rows, float mean, int bound, int cores) -> int", &select_config);
    m.def("quant_gmm_cores(int device) -> int", &gemm_cores);
    m.def("quant_gmm(Tensor x, Tensor packed, Tensor scales, Tensor routing, "
          "Tensor(a!) out, Tensor(b!) workspace, int bm, bool int4) -> ()", &run);
}
} // namespace dsv41
