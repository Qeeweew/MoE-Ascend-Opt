#include "torch.h"
#include "tiling.h"
#include <map>
#include <mutex>

extern "C" int rtGetL2CacheOffset(uint32_t device, uint64_t *offset);

#define DECLARE(B) extern "C" void dsv41_quant_gmm_bm##B(const dsv41::gmm::Arguments &, int, int)
DECLARE(16);
DECLARE(128);
DECLARE(256);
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
class BoundQuantGemm : public torch::CustomClassHolder {
    Geometry geometry_;
    FastDiv32 ndiv_;
    std::array<at::Tensor, 6> tensors_;
    int cores_, metadata_;
    WeightEncoding encoding_;
    uint64_t alias_;

  public:
    BoundQuantGemm(Geometry geometry, std::array<at::Tensor, 6> tensors, int cores, bool metadata,
                   bool int4, uint64_t alias)
        : geometry_(geometry), ndiv_(make_divisor(geometry[N] / geometry[BN])),
          tensors_(std::move(tensors)), cores_(cores), metadata_(metadata),
          encoding_(int4 ? WeightEncoding::Int4Fp16
                    : tensors_[2].scalar_type() == at::kByte ? WeightEncoding::Mxfp4Byte
                                                            : WeightEncoding::Mxfp4Fp16),
          alias_(alias) {}
    at::Tensor workspace() const { return tensors_[5]; }
    int64_t block_m() const { return geometry_[BM]; }
    void run() {
        c10_npu::NPUGuard guard(tensors_[0].device());
        auto stream = c10_npu::getCurrentNPUStream(tensors_[0].get_device());
        for (const auto &t : tensors_)
            record(t, stream);
        // Keep all tensor owners alive with the bound
        // call for the complete Graph lifetime; only output uses the L2 alias.
        auto output =
            reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(tensors_[4].data_ptr()) + alias_);
        Arguments args{stream.stream(),
                       cores_,
                       ptr(tensors_[0]),
                       ptr(tensors_[1]),
                       ptr(tensors_[2]),
                       ptr(tensors_[3]),
                       output,
                       ptr(tensors_[5]),
                       int(geometry_[K]),
                       int(geometry_[N]),
                       int(geometry_[PANEL_K]),
                       int(geometry_[STEP_K]),
                       int(tensors_[1].size(0)),
                       bool(metadata_),
                       encoding_,
                       ndiv_};
#define CASE(B)                                                                                    \
    case B:                                                                                        \
        return dsv41_quant_gmm_bm##B(args, geometry_[BN], geometry_[PACK_N])
        switch (geometry_[BM]) {
            CASE(16);
            CASE(128);
            CASE(256);
        }
#undef CASE
    }
};
class QuantGemm : public torch::CustomClassHolder {
    std::vector<Geometry> gs_;
    at::Device device_;
    bool metadata_, int4_;
    int64_t cores_;
    uint64_t alias_ = 0;
    std::map<std::pair<void *, int64_t>, at::Tensor> workspaces_;
    std::mutex mutex_;

  public:
    QuantGemm(int64_t k, int64_t n, int64_t bm, int64_t device, bool metadata, bool int4)
        : gs_(geometries(k, n, bm)), device_(c10::DeviceType::PrivateUse1, device),
          metadata_(metadata), int4_(int4) {
        TORCH_CHECK(device >= 0, "invalid GEMM device");
        c10_npu::NPUGuard guard(device_);
        cores_ = core_count(device, true);
        const char *soc = aclrtGetSocName();
        TORCH_CHECK(soc && std::string(soc).find("Ascend910B") == 0 &&
                        core_count(device) == 2 * cores_,
                    "native quantized GEMM requires Ascend 910B mixed cores");
        if (!bm || bm >= 128) {
            const int status = rtGetL2CacheOffset(device, &alias_);
            TORCH_CHECK(status == 0 && alias_, "910B L2 bypass alias unavailable: ", status);
        }
    }
    int64_t cores() const { return cores_; }
    int64_t select_bm(int64_t rows, double mean, int64_t bound) const {
        return gs_[select(gs_, rows, mean, bound, cores_)][BM];
    }
    c10::intrusive_ptr<BoundQuantGemm> bind(const at::Tensor &x, const at::Tensor &packed,
                                            const at::Tensor &scales, const at::Tensor &routing,
                                            const at::Tensor &out, double mean, int64_t bound,
                                            const std::optional<at::Tensor> &workspace) {
        TORCH_CHECK(x.dim() == 2 && packed.dim() == 2 && packed.size(0) > 0 &&
                        packed.size(0) <= INT32_MAX,
                    "matrix inputs and positive expert count required");
        auto idx = select(gs_, x.size(0), mean, bound, cores_);
        const auto &g = gs_[idx];
        const auto experts = packed.size(0), rows = x.size(0);
        check(x, at::kHalf, device_, {rows, g[K]});
        check(packed, at::kInt, device_, {experts, g[K] * g[N] / 8});
        if (int4_) {
            TORCH_CHECK_VALUE(scales.scalar_type() == at::kHalf, "INT4 requires FP16 scales");
        } else {
            TORCH_CHECK_VALUE(scales.scalar_type() != at::kHalf || Mxfp4Fp16Scales,
                              "MXFP4 FP16 scales are disabled; use byte scales or rebuild with "
                              "--enable-mxfp4-fp16-scales for reference comparisons");
            TORCH_CHECK_VALUE(scales.scalar_type() == at::kByte ||
                                  (Mxfp4Fp16Scales && scales.scalar_type() == at::kHalf),
                              "MXFP4 requires preprocessed uint8 scales");
        }
        check(scales, scales.scalar_type(), device_, {experts, g[K] * g[N] / 32});
        check(out, at::kHalf, device_, {rows, g[N]});
        check(routing, at::kLong, device_);
        TORCH_CHECK(routing.dim() == 1 &&
                        routing.numel() >= (metadata_ ? 4 + 4 * experts : experts),
                    "routing capacity must cover all experts");
        c10_npu::NPUGuard guard(device_);
        auto stream = c10_npu::getCurrentNPUStream(device_.index());
        const auto count = cores_ * 2 * g[STEP_K] * g[BN];
        at::Tensor scratch;
        if (workspace)
            scratch = *workspace;
        else {
            std::lock_guard<std::mutex> lock(mutex_);
            auto key = std::make_pair(stream.stream(), int64_t(idx));
            auto found = workspaces_.find(key);
            if (found == workspaces_.end()) {
                aclmdlRICaptureStatus status;
                aclmdlRI model;
                acl_check(aclmdlRICaptureGetInfo(stream.stream(), &status, &model),
                          "capture status");
                TORCH_CHECK(status == ACL_MODEL_RI_CAPTURE_STATUS_NONE,
                            "warm native workspace on the capture stream");
                found = workspaces_.emplace(key, at::empty({count}, x.options())).first;
            }
            scratch = found->second;
        }
        check(scratch, at::kHalf, device_);
        TORCH_CHECK(scratch.numel() >= count, "workspace needs ", count, " FP16 elements");
        disjoint({out, scratch}, {x, packed, scales, routing});
        return c10::make_intrusive<BoundQuantGemm>(
            g, std::array<at::Tensor, 6>{x, packed, scales, routing, out, scratch}, cores_,
            metadata_, int4_, g[BM] >= 128 ? alias_ : 0);
    }
};
} // namespace
TORCH_LIBRARY_FRAGMENT(dsv41, m) {
    m.def("quant_gmm_mxfp4_fp16_scales() -> bool", [] { return Mxfp4Fp16Scales; });
    m.def("quant_gmm_geometry(int k, int n, int bm) -> int[]", &geometry_config);
    m.def("quant_gmm_select(int k, int n, int rows, float mean, int bound, int cores) -> int",
          &select_config);
    m.class_<BoundQuantGemm>("BoundQuantGemm")
        .def("run", &BoundQuantGemm::run)
        .def("workspace", &BoundQuantGemm::workspace)
        .def("block_m", &BoundQuantGemm::block_m);
    m.class_<QuantGemm>("QuantGemm")
        .def(torch::init<int64_t, int64_t, int64_t, int64_t, bool, bool>())
        .def("cores", &QuantGemm::cores)
        .def("select_bm", &QuantGemm::select_bm)
        .def("bind", &QuantGemm::bind);
}
} // namespace dsv41
