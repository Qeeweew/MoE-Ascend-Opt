// AscendFlow's uniform offline ABI is adapted inside the Torch-NPU extension.
// libffi is needed only for its variable number of tensor/size arguments.
#include "common.h"
#include <dlfcn.h>
#include <ffi.h>
#include <array>
#include <map>
#include <mutex>

namespace dsv41 {
namespace {
class Library {
    void *handle_;

  public:
    explicit Library(const std::string &path)
        : handle_(dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)) {
        TORCH_CHECK(handle_, "cannot load AscendFlow library ", path, ": ", dlerror());
    }
    ~Library() {
        dlclose(handle_);
    }
    void *symbol(const std::string &name) const {
        dlerror();
        auto address = dlsym(handle_, name.c_str());
        const char *error = dlerror();
        TORCH_CHECK(!error && address, "missing AscendFlow ABI ", name, ": ",
                    error ? error : "null symbol");
        return address;
    }
};
using Key = std::tuple<int, uintptr_t, std::vector<int64_t>>;
class AscendFlowKernel : public torch::CustomClassHolder {
    Library library_;
    std::string metadata_;
    std::array<int64_t, 5> config_{};
    void *launch_, *query_ = nullptr;
    ffi_cif launch_cif_, query_cif_;
    std::vector<ffi_type *> launch_types_, query_types_;
    std::map<Key, at::Tensor> arenas_;
    std::mutex mutex_;
    bool closed_ = false;

  public:
    AscendFlowKernel(std::string path, std::string entry) : library_(path) {
        auto config =
            reinterpret_cast<int (*)(int64_t *)>(library_.symbol("kernel_config_" + entry));
        TORCH_CHECK(config(config_.data()) == 0, "invalid compiled kernel configuration");
        TORCH_CHECK(config_[0] > 0 && config_[1] >= 0 && config_[2] >= 0 && config_[2] <= 1,
                    "invalid AscendFlow launch arity");
        auto meta =
            reinterpret_cast<const char *(*)()>(library_.symbol("kernel_metadata_" + entry));
        metadata_ = meta();
        launch_ = library_.symbol("launch_" + entry);
        launch_types_.assign(1 + config_[0] + config_[2], &ffi_type_pointer);
        launch_types_.insert(launch_types_.end(), config_[1], &ffi_type_sint64);
        TORCH_CHECK(ffi_prep_cif(&launch_cif_, FFI_DEFAULT_ABI, launch_types_.size(),
                                 &ffi_type_sint, launch_types_.data()) == FFI_OK,
                    "invalid AscendFlow launch ABI");
        if (config_[2]) {
            query_ = library_.symbol("workspace_size_" + entry);
            query_types_.assign(1, &ffi_type_pointer);
            query_types_.insert(query_types_.end(), config_[1], &ffi_type_sint64);
            TORCH_CHECK(ffi_prep_cif(&query_cif_, FFI_DEFAULT_ABI, query_types_.size(),
                                     &ffi_type_sint, query_types_.data()) == FFI_OK,
                        "invalid AscendFlow workspace ABI");
        }
    }
    std::string metadata() const {
        return metadata_;
    }
    int64_t workspace_nbytes() {
        std::lock_guard<std::mutex> lock(mutex_);
        int64_t bytes = 0;
        for (const auto &item : arenas_)
            bytes += item.second.numel();
        return bytes;
    }
    void run(const std::vector<at::Tensor> &tensors, const std::vector<int64_t> &sizes) {
        TORCH_CHECK(tensors.size() == size_t(config_[0]) && sizes.size() == size_t(config_[1]),
                    "AscendFlow tensor/size argument count mismatch");
        for (int64_t size : sizes)
            TORCH_CHECK(size >= 0, "negative AscendFlow runtime size");
        const auto device = tensors.front().device();
        TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1,
                    "AscendFlow requires NPU tensors");
        c10_npu::NPUGuard guard(device);
        const auto stream = c10_npu::getCurrentNPUStream(device.index());
        // stream() drains Torch's host task queue on every invocation, including cached bindings.
        void *raw_stream = stream.stream();
        std::lock_guard<std::mutex> lock(mutex_);
        TORCH_CHECK(!closed_, "AscendFlow kernel runtime is closed");
        Key key{device.index(), reinterpret_cast<uintptr_t>(raw_stream), sizes};
        auto found = arenas_.find(key);
        if (found == arenas_.end()) {
            if (config_[3] || config_[4]) {
                int64_t cube = 0, vector = 0;
                acl_check(aclrtGetDeviceInfo(device.index(), ACL_DEV_ATTR_CUBE_CORE_NUM, &cube),
                          "cube cores");
                acl_check(aclrtGetDeviceInfo(device.index(), ACL_DEV_ATTR_VECTOR_CORE_NUM, &vector),
                          "vector cores");
                TORCH_CHECK(cube == config_[3] && vector == config_[4],
                            "compiled device resources differ; rebuild for this NPU");
            }
            uint64_t bytes = 0;
            if (query_) {
                void *output = &bytes;
                std::vector<void *> arguments{&output};
                for (const auto &size : sizes)
                    arguments.push_back(const_cast<int64_t *>(&size));
                ffi_arg status = 0;
                ffi_call(&query_cif_, FFI_FN(query_), &status, arguments.data());
                TORCH_CHECK(int(status) == 0 && bytes <= uint64_t(INT64_MAX - 511),
                            "invalid/overflowing AscendFlow workspace extent");
            }
            // Keep one aligned arena per stream and parameter binding for Graph replay.
            at::Tensor arena;
            if (query_)
                arena =
                    at::empty({int64_t(bytes) + 511}, tensors.front().options().dtype(at::kByte));
            found = arenas_.emplace(std::move(key), std::move(arena)).first;
        }
        std::vector<void *> pointers{raw_stream};
        pointers.reserve(1 + tensors.size() + config_[2]);
        for (const auto &tensor : tensors) {
            TORCH_CHECK(tensor.device() == device, "AscendFlow tensors must share one NPU");
            pointers.push_back(tensor.data_ptr());
            record(tensor, stream);
        }
        if (query_) {
            auto &arena = found->second;
            record(arena, stream);
            uintptr_t address = reinterpret_cast<uintptr_t>(arena.data_ptr());
            pointers.push_back(reinterpret_cast<void *>((address + 511) / 512 * 512));
        }
        std::vector<void *> arguments;
        for (auto &pointer : pointers)
            arguments.push_back(&pointer);
        for (const auto &size : sizes)
            arguments.push_back(const_cast<int64_t *>(&size));
        ffi_arg status = 0;
        ffi_call(&launch_cif_, FFI_FN(launch_), &status, arguments.data());
        TORCH_CHECK(int(status) == 0, "AscendFlow launch failed: ", int(status));
    }
    void close() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (closed_)
            return;
        // An explicit runtime close is a lifetime boundary; no synchronization in run().
        for (const auto &item : arenas_) {
            c10_npu::NPUGuard guard(
                c10::Device(c10::DeviceType::PrivateUse1, std::get<0>(item.first)));
            acl_check(aclrtSynchronizeStream(reinterpret_cast<void *>(std::get<1>(item.first))),
                      "aclrtSynchronizeStream");
        }
        arenas_.clear();
        closed_ = true;
    }
    ~AscendFlowKernel() override {
        // Torch records tensor lifetimes. Keep loaded launch code valid through explicit close.
        try {
            close();
        } catch (const std::exception &e) {
            TORCH_WARN(e.what());
        }
    }
};
void af_run(const c10::intrusive_ptr<AscendFlowKernel> &kernel,
            const std::vector<at::Tensor> &tensors, const std::vector<int64_t> &sizes) {
    kernel->run(tensors, sizes);
}
std::string af_metadata(const std::string &path, const std::string &entry) {
    Library library(path);
    auto meta = reinterpret_cast<const char *(*)()>(library.symbol("kernel_metadata_" + entry));
    return meta();
}
} // namespace
void register_ascendflow(torch::Library &m) {
    m.class_<AscendFlowKernel>("AscendFlowKernel")
        .def(torch::init<std::string, std::string>())
        .def("metadata", &AscendFlowKernel::metadata)
        .def("workspace_nbytes", &AscendFlowKernel::workspace_nbytes)
        .def("close", &AscendFlowKernel::close);
    m.def("af_run(__torch__.torch.classes.dsv41.AscendFlowKernel kernel, Tensor(a!)[] tensors, "
          "int[] sizes) -> ()",
          &af_run);
    m.def("af_metadata(str path, str entry) -> str", &af_metadata);
}
} // namespace dsv41
