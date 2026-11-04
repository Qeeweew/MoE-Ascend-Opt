#include "torch.h"
#include <dlfcn.h>
#include <map>
#include <memory>
#include <mutex>

extern "C" int rtGetL2CacheOffset(uint32_t device, uint64_t *offset);

namespace dsv41 {
namespace {
// Serialized compile-time geometry: K,N,BM,BN,PACK_N,PANEL_K,STEP_K,CK,MICRO_K,MX_MICRO_K.
enum Field : size_t { K, N, BM, BN, PACK_N, PANEL_K, STEP_K, CK, MICRO_K, MX_MICRO_K, Fields };
using Geometry = std::array<int64_t, Fields>;
std::vector<Geometry> geometries(at::IntArrayRef config) {
    TORCH_CHECK(!config.empty() && config.size() % Fields == 0, "invalid GEMM geometry");
    std::vector<Geometry> result(config.size() / Fields);
    for (size_t i = 0; i < result.size(); ++i) {
        std::copy_n(config.begin() + i * Fields, Fields, result[i].begin());
        const auto &g = result[i];
        TORCH_CHECK(
            std::all_of(g.begin(), g.end(), [](int64_t v) { return v > 0; }) &&
                (g[BM] == 16 || g[BM] == 32 || g[BM] == 64 || g[BM] == 128 || g[BM] == 256) &&
                g[K] % 32 == 0 && g[N] % g[BN] == 0 && g[BN] % g[PACK_N] == 0 &&
                4 * g[BM] * g[BN] <= 131072 && 4 * g[STEP_K] * (g[BM] + g[BN]) <= 524288,
            "invalid GEMM geometry budgets");
        TORCH_CHECK(g[K] == result[0][K] && g[N] == result[0][N] &&
                        g[PACK_N] == result[0][PACK_N] && g[PANEL_K] == result[0][PANEL_K],
                    "inconsistent GEMM weight layout");
    }
    return result;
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
        TORCH_CHECK(false, "complete native grouped GEMM family required");
    };
    mean = std::min(mean, double(bound));
    int bm = 16;
    for (int v : {32, 64, 128, 256})
        if (v <= mean)
            bm = v;
    if (bm < 128) {
        const auto &compact = gs[index(128)];
        if (bound > 16 && (compact[BM] * compact[BN] == 32768 || bm >= 32))
            return index(128);
        return index(bm);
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
int64_t select_config(at::IntArrayRef config, int64_t rows, double mean, int64_t bound,
                      int64_t cores) {
    const auto gs = geometries(config);
    return gs[select(gs, rows, mean, bound, cores)][BM];
}
struct Kernel {
    using Launch = void (*)(void *, int, void *, void *, void *, void *, void *, void *, int, int,
                            int64_t, int);
    void *handle = nullptr;
    Launch launch = nullptr;
    Geometry geometry;
    Kernel(const std::string &path, const Geometry &g) : geometry(g) {
        handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        TORCH_CHECK(handle, "load quantized GEMM: ", dlerror());
        launch = reinterpret_cast<Launch>(dlsym(handle, "dsv41_quant_gmm"));
        if (!launch) {
            dlclose(handle);
            handle = nullptr;
            TORCH_CHECK(false, "missing quantized GEMM launcher");
        }
    }
    ~Kernel() {
        if (handle)
            dlclose(handle);
    }
};
// Device launches are asynchronous. Retain modules process-wide, including
// eager calls whose Python operator owner is released before completion.
std::shared_ptr<Kernel> load_kernel(const std::string &path, const Geometry &g) {
    static std::mutex mutex;
    static std::map<std::string, std::shared_ptr<Kernel>> modules;
    std::lock_guard<std::mutex> lock(mutex);
    auto found = modules.find(path);
    if (found == modules.end())
        found = modules.emplace(path, std::make_shared<Kernel>(path, g)).first;
    TORCH_CHECK(found->second->geometry == g, "conflicting immutable GEMM geometry");
    return found->second;
}
class BoundQuantGemm : public torch::CustomClassHolder {
    std::shared_ptr<Kernel> kernel_;
    std::array<at::Tensor, 6> tensors_;
    int cores_, metadata_, int4_;
    uint64_t alias_;

  public:
    BoundQuantGemm(std::shared_ptr<Kernel> kernel, std::array<at::Tensor, 6> tensors, int cores,
                   bool metadata, bool int4, uint64_t alias)
        : kernel_(std::move(kernel)), tensors_(std::move(tensors)), cores_(cores),
          metadata_(metadata), int4_(int4), alias_(alias) {}
    at::Tensor workspace() const { return tensors_[5]; }
    int64_t block_m() const { return kernel_->geometry[BM]; }
    void run() {
        c10_npu::NPUGuard guard(tensors_[0].device());
        auto stream = c10_npu::getCurrentNPUStream(tensors_[0].get_device());
        for (const auto &t : tensors_)
            record(t, stream);
        // Keep the immutable plugin and all tensor owners alive with the bound
        // call for the complete Graph lifetime; only output uses the L2 alias.
        auto output =
            reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(tensors_[4].data_ptr()) + alias_);
        kernel_->launch(stream.stream(), cores_, ptr(tensors_[0]), ptr(tensors_[1]),
                        ptr(tensors_[2]), ptr(tensors_[3]), output, ptr(tensors_[5]),
                        tensors_[1].size(0), metadata_, tensors_[0].size(0), int4_);
    }
};
class QuantGemm : public torch::CustomClassHolder {
    std::vector<Geometry> gs_;
    std::vector<std::shared_ptr<Kernel>> kernels_;
    at::Device device_;
    bool metadata_, int4_;
    int64_t cores_;
    uint64_t alias_ = 0;
    std::map<std::pair<void *, int64_t>, at::Tensor> workspaces_;
    std::mutex mutex_;

  public:
    QuantGemm(std::vector<std::string> paths, std::vector<int64_t> config, int64_t device,
              bool metadata, bool int4)
        : gs_(geometries(config)), device_(c10::DeviceType::PrivateUse1, device),
          metadata_(metadata), int4_(int4) {
        TORCH_CHECK(paths.size() == gs_.size() && device >= 0, "invalid GEMM family/device");
        c10_npu::NPUGuard guard(device_);
        cores_ = core_count(device, true);
        const char *soc = aclrtGetSocName();
        TORCH_CHECK(soc && std::string(soc).find("Ascend910B") == 0 &&
                        core_count(device) == 2 * cores_,
                    "native quantized GEMM requires Ascend 910B mixed cores");
        for (size_t i = 0; i < paths.size(); ++i) {
            kernels_.push_back(load_kernel(paths[i], gs_[i]));
            if (gs_[i][BM] >= 128 && !alias_) {
                const int status = rtGetL2CacheOffset(device, &alias_);
                TORCH_CHECK(status == 0 && alias_, "910B L2 bypass alias unavailable: ", status);
            }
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
        check(scales, at::kHalf, device_, {experts, g[K] * g[N] / 32});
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
            kernels_[idx], std::array<at::Tensor, 6>{x, packed, scales, routing, out, scratch},
            cores_, metadata_, int4_, g[BM] >= 128 ? alias_ : 0);
    }
};
} // namespace
TORCH_LIBRARY_FRAGMENT(dsv41, m) {
    m.def("quant_gmm_select(int[] config, int rows, float mean, int bound, int cores) -> int",
          &select_config);
    m.class_<BoundQuantGemm>("BoundQuantGemm")
        .def("run", &BoundQuantGemm::run)
        .def("workspace", &BoundQuantGemm::workspace)
        .def("block_m", &BoundQuantGemm::block_m);
    m.class_<QuantGemm>("QuantGemm")
        .def(torch::init<std::vector<std::string>, std::vector<int64_t>, int64_t, bool, bool>())
        .def("cores", &QuantGemm::cores)
        .def("select_bm", &QuantGemm::select_bm)
        .def("bind", &QuantGemm::bind);
}
} // namespace dsv41
