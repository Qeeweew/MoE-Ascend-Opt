#pragma once

// Host-only DeepJIT integration. Device pipelines must not include this header.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <c10/util/Exception.h>
#include <deep_jit/backend/ascend/kernel.hpp>

namespace native_jit {

void configure(const std::string &source_root, const std::string &signature,
               const std::string &cache_root);

// Reuses an operator's checked host launch path to prepare kernels without
// executing device work. Used by bind() and explicit precompilation only.
bool preparing_only();
class PrepareOnlyScope {
    bool previous_;

  public:
    PrepareOnlyScope();
    ~PrepareOnlyScope();
    PrepareOnlyScope(const PrepareOnlyScope &) = delete;
    PrepareOnlyScope &operator=(const PrepareOnlyScope &) = delete;
};

// Declare operator entries static thread_local. A warm launch performs one
// device-slot access, with no runtime lock, source hashing or disk-cache lookup.
// Flags describe dataflow/encoding and bind-stable geometry. Compile only the
// configurations actually used; live lengths and routing stay dynamic.
// Persistent entries bind a queried worker plan and launch that exact grid.
class Kernel {
    std::string tag_;
    std::string source_;
    std::vector<std::string> flags_;
    std::vector<std::shared_ptr<deep_jit::ascend::Kernel>> devices_;
    uint32_t workers_;

  public:
    Kernel(const char *tag, const char *relative_source, std::vector<std::string> flags = {},
           uint32_t workers = 0);
    const std::shared_ptr<deep_jit::ascend::Kernel> &prepare();

    // The prepared persistent plan owns the launch grid; callers cannot clip it.
    template <class... Args> void launch_persistent(void *stream, const Args &...args) {
        TORCH_CHECK(workers_ > 0, "bind a worker plan before persistent launch");
        const auto &handle = prepare();
        if (preparing_only())
            return;
        deep_jit::ascend::LaunchOptions options;
        options.stream = stream;
        options.num_blocks = static_cast<int>(workers_);
        options.num_ubuf_bytes = 0;
        options.num_launch_timeout_secs = 0;
        handle->launch(options, args...);
    }

};

} // namespace native_jit
