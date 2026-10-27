#include "mxfp4_moe_torch.h"
#include <torch/library.h>

#ifdef WITH_NPU
#include <acl/acl_rt.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <arm_neon.h>
#include <cstdio>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

namespace {
struct Pinned {
    void* data = nullptr;
    size_t size = 0;
    ~Pinned() { if (data) aclrtFreeHost(data); }
    void allocate(size_t bytes) {
        size = bytes;
        TORCH_CHECK(aclrtMallocHost(&data, std::max<size_t>(bytes, 1)) == ACL_SUCCESS, "MXFP4 pinned allocation failed");
    }
};

struct MXFP4MoEContext : torch::CustomClassHolder {
    c10::intrusive_ptr<MXFP4MoEHandle> handle;
    Pinned input, ids, weights, output;
    std::vector<float> input_float;
    int m, h, topk;
    at::ScalarType dtype;
    std::mutex mutex;
    std::condition_variable ready;
    bool in_flight = false, done = false;
    // Monotonic host timestamps, for checking overlap without device/host
    // clock calibration. Read only after synchronizing the owning stream.
    int64_t submit_ns = 0, compute_start_ns = 0, compute_end_ns = 0, join_ns = 0;
    std::vector<int64_t> timing() {
        std::lock_guard<std::mutex> lock(mutex);
        return {submit_ns, compute_start_ns, compute_end_ns, join_ns};
    }
    MXFP4MoEContext(c10::intrusive_ptr<MXFP4MoEHandle> engine, int64_t rows, int64_t k, int64_t dtype_code)
        : handle(std::move(engine)) {
        TORCH_CHECK(rows >= 0 && rows <= std::numeric_limits<int>::max() && k > 0 && k <= std::numeric_limits<int>::max(), "invalid MXFP4 context shape");
        TORCH_CHECK(dtype_code >= 0 && dtype_code <= 2, "MXFP4 context dtype: 0=fp16, 1=bf16, 2=fp32");
        m = int(rows); topk = int(k); h = handle->engine->config().hidden;
        dtype = dtype_code == 0 ? at::kHalf : dtype_code == 1 ? at::kBFloat16 : at::kFloat;
        input.allocate(size_t(m) * h * (dtype_code == 2 ? 4 : 2));
        ids.allocate(size_t(m) * topk * 4); weights.allocate(size_t(m) * topk * 4);
        output.allocate(size_t(m) * h * 4);
        input_float.resize(size_t(m) * h);
    }
};

int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

void compute_callback(void* pointer) noexcept {
    auto& ctx = *static_cast<MXFP4MoEContext*>(pointer);
    try {
        const float* input;
        if (ctx.dtype == at::kFloat) input = static_cast<const float*>(ctx.input.data);
        else {
            const auto* raw = static_cast<const uint16_t*>(ctx.input.data);
            for (size_t j = 0; j < size_t(ctx.m) * ctx.h; j += 4) {
                auto value = ctx.dtype == at::kBFloat16
                    ? vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(raw + j), 16))
                    : vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(raw + j)));
                vst1q_f32(ctx.input_float.data() + j, value);
            }
            input = ctx.input_float.data();
        }
        ctx.handle->engine->forward(ctx.m, ctx.topk, input, static_cast<const int32_t*>(ctx.ids.data),
                                    static_cast<const float*>(ctx.weights.data), static_cast<float*>(ctx.output.data));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "MXFP4 MoE callback failed: %s\n", e.what());
        std::terminate();  // Never propagate an exception across the CANN C callback ABI.
    }
}

// A coordinator must not occupy a NUMA compute worker: engine->forward waits
// for those workers. One process-wide coordinator also preserves ordering
// between layers sharing the CPU pools and avoids one thread per Graph shape.
class Executor {
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<MXFP4MoEContext*> jobs;
    bool stop = false;
    std::thread worker;
    void run() {
        for (;;) {
            MXFP4MoEContext* ctx;
            {
                std::unique_lock<std::mutex> lock(mutex);
                ready.wait(lock, [&] { return stop || !jobs.empty(); });
                if (stop && jobs.empty()) return;
                ctx = jobs.front(); jobs.pop_front();
            }
            {
                std::lock_guard<std::mutex> lock(ctx->mutex);
                ctx->compute_start_ns = now_ns();
            }
            compute_callback(ctx);
            {
                std::lock_guard<std::mutex> lock(ctx->mutex);
                ctx->compute_end_ns = now_ns();
                ctx->done = true;
            }
            ctx->ready.notify_one();
        }
    }
    Executor() : worker(&Executor::run, this) {}
public:
    static Executor& instance() { static Executor value; return value; }
    ~Executor() {
        { std::lock_guard<std::mutex> lock(mutex); stop = true; }
        ready.notify_one();
        worker.join();
    }
    void submit(MXFP4MoEContext* ctx) {
        { std::lock_guard<std::mutex> lock(mutex); jobs.push_back(ctx); }
        ready.notify_one();
    }
};

void start_callback(void* pointer) noexcept {
    auto* ctx = static_cast<MXFP4MoEContext*>(pointer);
    {
        std::lock_guard<std::mutex> lock(ctx->mutex);
        if (ctx->in_flight) std::terminate();
        ctx->in_flight = true; ctx->done = false;
        ctx->submit_ns = now_ns();
        ctx->compute_start_ns = ctx->compute_end_ns = ctx->join_ns = 0;
    }
    Executor::instance().submit(ctx);
}

void join_callback(void* pointer) noexcept {
    auto* ctx = static_cast<MXFP4MoEContext*>(pointer);
    std::unique_lock<std::mutex> lock(ctx->mutex);
    ctx->join_ns = now_ns();
    if (!ctx->in_flight) std::terminate();
    ctx->ready.wait(lock, [&] { return ctx->done; });
    ctx->in_flight = false;
}

void check_input(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& weights,
                 const c10::intrusive_ptr<MXFP4MoEContext>& ctx) {
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1 && x.is_contiguous() &&
                x.dim() == 2 && x.size(0) == ctx->m && x.size(1) == ctx->h && x.scalar_type() == ctx->dtype,
                "invalid MXFP4 NPU input/context");
    TORCH_CHECK(ids.device() == x.device() && ids.is_contiguous() && ids.scalar_type() == at::kInt &&
                ids.dim() == 2 && ids.size(0) == ctx->m && ids.size(1) == ctx->topk,
                "invalid MXFP4 NPU route ids");
    TORCH_CHECK(weights.device() == x.device() && weights.is_contiguous() && weights.scalar_type() == at::kFloat && weights.sizes() == ids.sizes(),
                "invalid MXFP4 NPU routing weights");
}

void copy_input(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& weights,
                const c10::intrusive_ptr<MXFP4MoEContext>& ctx) {
    if (!ctx->m) return;
    const auto stream = c10_npu::getCurrentNPUStream(x.get_device()).stream();
    for (const auto& pair : {std::make_pair(&ctx->input, &x), std::make_pair(&ctx->ids, &ids), std::make_pair(&ctx->weights, &weights)})
        TORCH_CHECK(aclrtMemcpyAsync(pair.first->data, pair.first->size, pair.second->const_data_ptr(), pair.second->nbytes(),
                                    ACL_MEMCPY_DEVICE_TO_HOST, stream) == ACL_SUCCESS, "MXFP4 D2H copy failed");
}

void copy_output(at::Tensor& out, const c10::intrusive_ptr<MXFP4MoEContext>& ctx) {
    TORCH_CHECK(out.device().type() == c10::DeviceType::PrivateUse1 && out.is_contiguous() &&
                out.scalar_type() == at::kFloat && out.dim() == 2 && out.size(0) == ctx->m && out.size(1) == ctx->h,
                "MXFP4 NPU output must be contiguous FP32 [M,H]");
    if (!ctx->m) return;
    const auto stream = c10_npu::getCurrentNPUStream(out.get_device()).stream();
    TORCH_CHECK(aclrtMemcpyAsync(out.mutable_data_ptr(), out.nbytes(), ctx->output.data, ctx->output.size,
                                ACL_MEMCPY_HOST_TO_DEVICE, stream) == ACL_SUCCESS, "MXFP4 H2D copy failed");
}

void forward_out(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& weights,
                 const c10::intrusive_ptr<MXFP4MoEContext>& ctx, at::Tensor& out) {
    check_input(x, ids, weights, ctx);
    copy_input(x, ids, weights, ctx);
    if (ctx->m) {
        const auto stream = c10_npu::getCurrentNPUStream(x.get_device()).stream();
        TORCH_CHECK(aclrtLaunchCallback(compute_callback, ctx.get(), ACL_CALLBACK_BLOCK, stream) == ACL_SUCCESS, "MXFP4 callback launch failed");
    }
    copy_output(out, ctx);
}

void forward_start(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& weights,
                   const c10::intrusive_ptr<MXFP4MoEContext>& ctx) {
    check_input(x, ids, weights, ctx);
    // Initialize the coordinator on the caller thread before capture submits
    // callbacks; captured nodes only reference stable, caller-owned contexts.
    (void)Executor::instance();
    copy_input(x, ids, weights, ctx);
    if (!ctx->m) return;
    const auto stream = c10_npu::getCurrentNPUStream(x.get_device()).stream();
    TORCH_CHECK(aclrtLaunchCallback(start_callback, ctx.get(), ACL_CALLBACK_BLOCK, stream) == ACL_SUCCESS, "MXFP4 async start launch failed");
}

void forward_wait(at::Tensor& out, const c10::intrusive_ptr<MXFP4MoEContext>& ctx) {
    if (ctx->m) {
        const auto stream = c10_npu::getCurrentNPUStream(out.get_device()).stream();
        TORCH_CHECK(aclrtLaunchCallback(join_callback, ctx.get(), ACL_CALLBACK_BLOCK, stream) == ACL_SUCCESS, "MXFP4 async join launch failed");
    }
    copy_output(out, ctx);
}
// Submit one complete expert while the GIL is released by the dispatcher.
// Device arithmetic stays in the separately built Ascend C library; this is
// only a host bridge around its raw launches and existing Torch-NPU GEMMs.
void prefill_expert(const at::Tensor& x, const at::Tensor& order, const at::Tensor& routing,
                    at::Tensor& output, const at::Tensor& gu, const at::Tensor& down,
                    at::Tensor& gathered, at::Tensor& gateup, at::Tensor& activated, at::Tensor& y,
                    int64_t first, int64_t count, double limit, int64_t cores,
                    const std::vector<int64_t>& functions) {
    TORCH_CHECK(functions.size() == 3 && functions[0] && functions[1] && functions[2] &&
                cores > 0 && cores <= UINT32_MAX, "invalid prefill native launch table");
    TORCH_CHECK(x.dim() == 2 && routing.dim() == 2 && gathered.dim() == 2 && down.dim() == 2,
                "invalid prefill tensor ranks");
    const int64_t h = x.size(1), inter = down.size(1), topk = routing.size(1), tile = gathered.size(0);
    TORCH_CHECK(tile > 0 && count >= 0 && first >= 0 && first <= order.numel() &&
                count <= order.numel() - first && routing.size(0) == x.size(0) && topk > 0 &&
                order.numel() == routing.numel(), "invalid prefill route interval");
    auto check = [&](const at::Tensor& t, at::ScalarType type, at::IntArrayRef shape) {
        TORCH_CHECK(t.device() == x.device() && t.device().type() == c10::DeviceType::PrivateUse1 &&
                    t.scalar_type() == type && t.is_contiguous() && t.sizes() == shape,
                    "invalid prefill workspace tensor");
    };
    check(x, at::kBFloat16, {x.size(0), h}); check(order, at::kLong, {routing.numel()});
    check(routing, at::kFloat, {x.size(0), topk}); check(output, at::kFloat, {x.size(0), h});
    check(gu, at::kBFloat16, {2*inter, h}); check(down, at::kBFloat16, {h, inter});
    check(gathered, at::kBFloat16, {tile, h}); check(gateup, at::kBFloat16, {tile, 2*inter});
    check(activated, at::kBFloat16, {tile, inter}); check(y, at::kBFloat16, {tile, h});
    using Gather = void(*)(void*, uint32_t, void*, void*, void*, int64_t, int64_t, int64_t, int64_t);
    using Activate = void(*)(void*, uint32_t, void*, void*, int64_t, int64_t, float);
    using Scatter = void(*)(void*, uint32_t, void*, void*, void*, void*, int64_t, int64_t, int64_t, int64_t);
    auto gather = reinterpret_cast<Gather>(uintptr_t(functions[0]));
    auto activate = reinterpret_cast<Activate>(uintptr_t(functions[1]));
    auto scatter = reinterpret_cast<Scatter>(uintptr_t(functions[2]));
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    auto gu_t = gu.t(), down_t = down.t();
    for (int64_t offset = 0; offset < count; offset += tile) {
        const int64_t rows = std::min(tile, count - offset);
        // stream() must flush Torch's host task queue after each mm_out.
        gather(stream.stream(), uint32_t(cores), x.data_ptr(), order.data_ptr(), gathered.data_ptr(),
               first + offset, rows, h, topk);
        auto gx = gathered.narrow(0, 0, rows), go = gateup.narrow(0, 0, rows);
        at::mm_out(go, gx, gu_t);
        activate(stream.stream(), uint32_t(cores), gateup.data_ptr(), activated.data_ptr(), rows, inter, float(limit));
        auto ax = activated.narrow(0, 0, rows), yo = y.narrow(0, 0, rows);
        at::mm_out(yo, ax, down_t);
        scatter(stream.stream(), uint32_t(cores), y.data_ptr(), order.data_ptr(), routing.data_ptr(), output.data_ptr(),
                first + offset, rows, h, topk);
    }
}
}  // namespace

void register_mxfp4_moe_npu(torch::Library& m) {
    m.class_<MXFP4MoEContext>("MXFP4MoEContext")
        .def(torch::init<c10::intrusive_ptr<MXFP4MoEHandle>, int64_t, int64_t, int64_t>())
        .def("timing", &MXFP4MoEContext::timing);
    m.def("mxfp4_moe_npu_out(Tensor x, Tensor ids, Tensor weights, __torch__.torch.classes.nanovllm.MXFP4MoEContext context, Tensor(a!) out) -> ()");
    static torch::Library device_impl(torch::Library::IMPL, "nanovllm", c10::DispatchKey::PrivateUse1, __FILE__, __LINE__);
    device_impl.impl("mxfp4_moe_npu_out", &forward_out);
    m.def("mxfp4_moe_npu_start(Tensor x, Tensor ids, Tensor weights, __torch__.torch.classes.nanovllm.MXFP4MoEContext context) -> ()");
    m.def("mxfp4_moe_npu_wait_out(Tensor(a!) out, __torch__.torch.classes.nanovllm.MXFP4MoEContext context) -> ()");
    device_impl.impl("mxfp4_moe_npu_start", &forward_start);
    device_impl.impl("mxfp4_moe_npu_wait_out", &forward_wait);
    m.def("mxfp4_prefill_expert(Tensor x, Tensor order, Tensor routing, Tensor(a!) output, Tensor gu, Tensor down, Tensor(b!) gathered, Tensor(c!) gateup, Tensor(d!) activated, Tensor(e!) y, int first, int count, float limit, int cores, int[] functions) -> ()");
    device_impl.impl("mxfp4_prefill_expert", &prefill_expert);
}
#endif
