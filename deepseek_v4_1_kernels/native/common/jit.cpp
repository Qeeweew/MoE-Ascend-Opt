#include "jit.h"
#include "jit_compile_lock.h"
#include <ATen/core/ivalue.h>
#include <c10/util/Exception.h>
#include <filesystem>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <deep_jit/backend/ascend/backend.hpp>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>
#include <torch_npu/csrc/core/npu/NPUGraphsUtils.h>

namespace native_jit {
namespace {
using Runtime = deep_jit::Runtime<deep_jit::Ascend>;
struct Configuration {
    std::filesystem::path root;
    std::filesystem::path toolkit_root;
    std::string signature;
    std::string cache;
};
Configuration config;
std::mutex prepare_mutex;
std::unordered_map<int, std::unique_ptr<Runtime>> runtimes;
thread_local bool prepare_only = false;

std::filesystem::path selected_toolkit_root() {
    const auto toolkit = deep_jit::Ascend::find_ascend_toolkit();
    return std::filesystem::canonical(toolkit.bisheng.parent_path().parent_path());
}

Runtime &runtime(int device) {
    auto &value = runtimes[device];
    if (!value) {
        TORCH_CHECK(!config.root.empty(), "configure DeepJIT before preparing native operators");
        TORCH_CHECK(selected_toolkit_root() == config.toolkit_root,
                    "Ascend toolkit changed after native configuration; restart and rebuild ",
                    "with the selected SDK");
        std::vector<std::string> prefixes;
        for (const auto &directory : std::filesystem::directory_iterator(config.root / "native")) {
            if (directory.is_directory())
                prefixes.push_back(directory.path().filename().string() + "/");
        }
        value = std::make_unique<Runtime>(deep_jit::Config(
            config.root, "DSV41", config.signature,
            {config.root / "native", config.root / "third_party/catlass/include"}, prefixes));
    }
    return *value;
}
} // namespace

void configure(const std::string &source_root, const std::string &signature,
               const std::string &cache_root) {
    const std::lock_guard lock(prepare_mutex);
    const auto root = std::filesystem::canonical(source_root);
    const auto toolkit_root = selected_toolkit_root();
    TORCH_CHECK(std::filesystem::is_directory(root / "native"), "missing native source snapshot");
    TORCH_CHECK(config.root.empty() ||
                    (config.root == root && config.toolkit_root == toolkit_root &&
                     config.signature == signature && config.cache == cache_root),
                "native JIT source snapshot is already configured; restart to change it");
    config = {root, toolkit_root, signature, cache_root};
    if (!cache_root.empty()) {
        TORCH_CHECK(::setenv("DSV41_JIT_CACHE_DIR", cache_root.c_str(), 1) == 0,
                    "could not configure native JIT cache");
    }
}

bool preparing_only() {
    return prepare_only;
}
PrepareOnlyScope::PrepareOnlyScope() : previous_(prepare_only) {
    prepare_only = true;
}
PrepareOnlyScope::~PrepareOnlyScope() {
    prepare_only = previous_;
}

Kernel::Kernel(const char *tag, const char *relative_source, std::vector<std::string> flags,
               uint32_t workers)
    : tag_(tag), source_(relative_source), flags_(std::move(flags)), workers_(workers) {}

const std::shared_ptr<deep_jit::ascend::Kernel> &Kernel::prepare() {
    const int device = c10_npu::current_device();
    TORCH_CHECK(device >= 0, "native JIT requires a current NPU device");
    if (static_cast<size_t>(device) < devices_.size() && devices_[device])
        return devices_[device];
    TORCH_CHECK(c10_npu::currentStreamCaptureStatusMayInitCtx() == c10_npu::CaptureStatus::None,
                "cold native kernel ", tag_, " during Graph capture; bind/prewarm it first");
    const std::lock_guard lock(prepare_mutex);
    auto &jit = runtime(device);
    const auto path = config.root / "native" / source_;
    TORCH_CHECK(std::filesystem::is_regular_file(path),
                "missing native kernel source: ", path.string());
    deep_jit::ascend::CompilerOptions options;
    options.extra_bisheng_flags = flags_;
    const auto source = deep_jit::read(path);
    const auto digest = jit.cache_key(source, jit.default_compiler_options.override_with(options));
    bool hit;
    size_t root;
    {
        // Let DeepJIT select the cache root, including its existing IO fallback.
        auto entry = jit.disk_cache.entry(tag_, digest);
        hit = entry.hit;
        root = entry.root_index;
    }
    std::shared_ptr<deep_jit::ascend::Kernel> kernel;
    if (hit) {
        kernel = jit.compile(tag_, source, options);
    } else {
        // Cold preparation only: wait per complete source/options digest, then
        // DeepJIT rechecks its disk cache before deciding whether to compile.
        CompileLock compile_lock(jit.disk_cache.paths[root], digest);
        kernel = jit.compile(tag_, source, options);
    }
    TORCH_CHECK(kernel, "native runtime must not use DeepJIT dry-run mode");
    if (static_cast<size_t>(device) >= devices_.size())
        devices_.resize(device + 1);
    devices_[device] = std::move(kernel);
    return devices_[device];
}

} // namespace native_jit
