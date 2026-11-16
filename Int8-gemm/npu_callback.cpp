#include <torch/custom_class.h>
#include <torch/library.h>
#include <acl/acl_rt.h>
#include <atomic>
#include <thread>
#include <sstream>

namespace {
class NpuCallbackManager : public torch::CustomClassHolder {
public:
    // stream_ptr: Python 侧传入 int(stream) 的数值
    NpuCallbackManager(int64_t stream_ptr, int64_t device_id)
        : device_id_((int)device_id),
          stream_(reinterpret_cast<aclrtStream>((uintptr_t)stream_ptr)),
          stop_flag_(false)
    {
        TORCH_CHECK(stream_ != nullptr, "NpuCallbackManager: stream_ptr is null");

        callback_thread_ = std::thread(&NpuCallbackManager::process_loop, this);

        std::ostringstream oss;
        oss << callback_thread_.get_id();
        uint64_t tid = std::stoull(oss.str());

        aclError err = aclrtSubscribeReport(tid, stream_);
        TORCH_CHECK(err == ACL_SUCCESS, "aclrtSubscribeReport failed: ", err);
    }

    ~NpuCallbackManager() override {
        stop_flag_.store(true);

        std::ostringstream oss;
        oss << callback_thread_.get_id();
        uint64_t tid = std::stoull(oss.str());

        (void)aclrtSetDevice(device_id_);
        (void)aclrtUnSubscribeReport(tid, stream_);

        if (callback_thread_.joinable()) callback_thread_.join();
    }

private:
    void process_loop() {
        aclError err = aclrtSetDevice(device_id_);
        if (err != ACL_SUCCESS) return;

        while (!stop_flag_.load()) {
            (void)aclrtProcessReport(100);
        }
    }

    int device_id_;
    aclrtStream stream_{nullptr};
    std::thread callback_thread_;
    std::atomic<bool> stop_flag_;
};
}
TORCH_LIBRARY_FRAGMENT(nanovllm, m) {
    m.class_<NpuCallbackManager>("NpuCallbackManager")
        .def(torch::init<int64_t, int64_t>());
}
