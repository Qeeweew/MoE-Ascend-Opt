#include "mxfp4_moe_torch.h"
#include "quarot_moe_torch.h"
#include "numa_threadpool.h"
#include <torch/library.h>

#ifdef WITH_NPU
#include <acl/acl_rt.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <arm_neon.h>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <unistd.h>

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

inline void fp32_to_bf16_rne(const float* src, uint16_t* dst, size_t n) noexcept {
    const uint32x4_t ones = vdupq_n_u32(1);
    const uint32x4_t bias_base = vdupq_n_u32(0x7FFFu);
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    const uint32x4_t mant_mask = vdupq_n_u32(0x007FFFFFu);
    const uint32x4_t nan_qbit = vdupq_n_u32(0x00400000u);
    size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        uint32x4_t u = vreinterpretq_u32_f32(vld1q_f32(src + j));
        uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), ones);
        uint32x4_t rounded = vaddq_u32(u, vaddq_u32(bias_base, lsb));
        uint32x4_t is_nan = vandq_u32(
            vceqq_u32(vandq_u32(u, exp_mask), exp_mask),
            vtstq_u32(u, mant_mask));
        uint32x4_t fixed = vbslq_u32(is_nan, vorrq_u32(u, nan_qbit), rounded);
        vst1_u16(dst + j, vshrn_n_u32(fixed, 16));
    }
    for (; j < n; ++j) {
        uint32_t u;
        std::memcpy(&u, src + j, 4);
        if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0)
            dst[j] = uint16_t((u | 0x00400000u) >> 16);
        else
            dst[j] = uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
}

inline void fp32_to_fp16(const float* src, uint16_t* dst, size_t n) noexcept {
    size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        float16x4_t v = vcvt_f16_f32(vld1q_f32(src + j));
        vst1_u16(dst + j, vreinterpret_u16_f16(v));
    }
    for (; j < n; ++j) {
        float tmp[4] = {src[j], 0.f, 0.f, 0.f};
        uint16_t out[4];
        vst1_u16(out, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(tmp))));
        dst[j] = out[0];
    }
}

struct MXFP4MoEContext : torch::CustomClassHolder {
    c10::intrusive_ptr<RoutedMoEHandle> handle;
    Pinned input, ids, weights, output, output_narrow;
    std::vector<float> input_float;
    int m, h, topk;
    at::ScalarType dtype;
    std::mutex mutex;
    std::condition_variable ready;
    bool in_flight = false;
    std::atomic<int> state{0};           // 0=idle, 1=running, 2=done
    std::atomic<int> waiter_sleeping{0}; // Dekker flag guarded by mutex on join slow path
    // Monotonic host timestamps, for checking overlap without device/host
    // clock calibration. Read only after synchronizing the owning stream.
    int64_t submit_ns = 0, compute_start_ns = 0, compute_end_ns = 0, join_ns = 0;
    std::vector<int64_t> timing() {
        std::lock_guard<std::mutex> lock(mutex);
        return {submit_ns, compute_start_ns, compute_end_ns, join_ns};
    }
    MXFP4MoEContext(c10::IValue engine, int64_t rows, int64_t k, int64_t dtype_code)
    {
        if (engine.type() == c10::getCustomClassType<c10::intrusive_ptr<QuaRotMoEHandle>>())
            handle = engine.toCustomClass<QuaRotMoEHandle>();
        else
            handle = engine.toCustomClass<MXFP4MoEHandle>();
        TORCH_CHECK(rows >= 0 && rows <= std::numeric_limits<int>::max() && k > 0 && k <= std::numeric_limits<int>::max(), "invalid MXFP4 context shape");
        TORCH_CHECK(dtype_code >= 0 && dtype_code <= 2, "MXFP4 context dtype: 0=fp16, 1=bf16, 2=fp32");
        m = int(rows); topk = int(k); h = handle->config().hidden;
        dtype = dtype_code == 0 ? at::kHalf : dtype_code == 1 ? at::kBFloat16 : at::kFloat;
        input.allocate(size_t(m) * h * (dtype_code == 2 ? 4 : 2));
        ids.allocate(size_t(m) * topk * 4); weights.allocate(size_t(m) * topk * 4);
        output.allocate(size_t(m) * h * 4);
        if (dtype != at::kFloat) {
            output_narrow.allocate(size_t(m) * h * 2);
        }
        input_float.resize(size_t(m) * h);
    }
};

int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool all_routes_masked(const MXFP4MoEContext& ctx) noexcept {
    const auto* ids = static_cast<const int32_t*>(ctx.ids.data);
    const size_t n = size_t(ctx.m) * size_t(ctx.topk);
    for (size_t j = 0; j < n; ++j) {
        if (ids[j] != -1) return false;
    }
    return true;
}

void zero_outputs(MXFP4MoEContext& ctx) noexcept {
    const size_t elems = size_t(ctx.m) * size_t(ctx.h);
    if (!elems) return;
    std::memset(ctx.output.data, 0, elems * 4);
    if (ctx.output_narrow.data) {
        std::memset(ctx.output_narrow.data, 0, elems * 2);
    }
}

class CallbackProfile {
    std::mutex mutex;
    std::FILE* file = nullptr;
public:
    CallbackProfile() {
        const char* prefix = std::getenv("NANOVLLM_MXFP4_PROFILE");
        if (!prefix || !*prefix) return;
        const auto path = std::string(prefix) + "." + std::to_string(getpid()) + ".csv";
        file = std::fopen(path.c_str(), "w");
        TORCH_CHECK(file, "cannot open MXFP4 callback profile: ", path);
        std::fprintf(file, "start_ns,end_ns,engine,rows,topk,active_experts,routes,weight_bytes,cpu_ms,nodes,workers,experts_m1,experts_m2,experts_m3,experts_m4,experts_m5,experts_m6,experts_m7,experts_m8,experts_m9plus\n");
        std::fflush(file);
    }
    ~CallbackProfile() { if (file) std::fclose(file); }
    bool enabled() const { return file != nullptr; }
    void record(const MXFP4MoEContext& ctx, int64_t start, int64_t end, const mxfp4::MoeStats& stats) {
        std::lock_guard<std::mutex> lock(mutex);
        std::fprintf(file, "%lld,%lld,%p,%d,%d,%d,%d,%zu,%.9f,%d,%d",
                     static_cast<long long>(start), static_cast<long long>(end),
                     static_cast<void*>(ctx.handle.get()), ctx.m, ctx.topk,
                     stats.active_experts, stats.routes, stats.streamed_weight_bytes,
                     stats.elapsed_ms, stats.nodes, stats.active_threads);
        std::vector<int> counts(ctx.handle->config().experts);
        const auto* ids = static_cast<const int32_t*>(ctx.ids.data);
        for (size_t j = 0; j < size_t(ctx.m) * ctx.topk; ++j)
            if (ids[j] >= 0) ++counts[ids[j]];
        std::array<int, 9> histogram{};
        for (int count : counts) if (count) ++histogram[std::min(count, 9) - 1];
        for (int count : histogram) std::fprintf(file, ",%d", count);
        std::fputc('\n', file);
        std::fflush(file);
    }
};

void compute_callback(void* pointer) noexcept {
    auto& ctx = *static_cast<MXFP4MoEContext*>(pointer);
    try {
        static CallbackProfile profile;
        if (all_routes_masked(ctx)) {
            const int64_t begin = profile.enabled() ? now_ns() : 0;
            zero_outputs(ctx);
            if (profile.enabled()) {
                mxfp4::MoeStats empty_stats{};
                profile.record(ctx, begin, now_ns(), empty_stats);
            }
            return;
        }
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
        const int64_t begin = profile.enabled() ? now_ns() : 0;
        const auto stats = ctx.handle->run(ctx.m, ctx.topk, input, static_cast<const int32_t*>(ctx.ids.data),
                                           static_cast<const float*>(ctx.weights.data), static_cast<float*>(ctx.output.data));
        if (ctx.output_narrow.data) {
            const size_t elems = size_t(ctx.m) * size_t(ctx.h);
            if (ctx.dtype == at::kBFloat16) {
                fp32_to_bf16_rne(static_cast<const float*>(ctx.output.data),
                                 static_cast<uint16_t*>(ctx.output_narrow.data), elems);
            } else if (ctx.dtype == at::kHalf) {
                fp32_to_fp16(static_cast<const float*>(ctx.output.data),
                             static_cast<uint16_t*>(ctx.output_narrow.data), elems);
            }
        }
        if (profile.enabled()) profile.record(ctx, begin, now_ns(), stats);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "MXFP4 MoE callback failed: %s\n", e.what());
        std::terminate();  // Never propagate an exception across the CANN C callback ABI.
    }
}

class Executor {
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<MXFP4MoEContext*> jobs;
    std::atomic<MXFP4MoEContext*> fast_slot{nullptr};
    std::atomic<uint64_t> queue_count{0};
    std::atomic<int> sleeping{0};
    bool stop = false;
    std::thread worker;
    bool has_work() const noexcept {
        return fast_slot.load(std::memory_order_acquire) != nullptr ||
               queue_count.load(std::memory_order_acquire) != 0;
    }
    void run() {
        // Keep the MoE dispatch thread NUMA-local to Node 0 on a dedicated core (-2,
        // disjoint from workers 0..19 and Node-0 launcher -1) so workspace allocations
        // and input/hidden quantization stay NUMA-local with zero core contention.
        if (numa_available() != -1) {
            nanovllm::detail::bind_this_thread_to_node_cpu(0, -2);
        }
        for (;;) {
            MXFP4MoEContext* ctx = fast_slot.exchange(nullptr, std::memory_order_acq_rel);
            if (!ctx) {
                const uint64_t budget = nanovllm::detail::spin_budget_ticks();
                if (budget > 0 && !has_work()) {
                    const uint64_t t0 = nanovllm::detail::read_timer_ticks();
                    while (!has_work()) {
                        for (int k = 0; k < 64; ++k) {
                            nanovllm::detail::cpu_pause();
                            if (has_work()) break;
                        }
                        if (nanovllm::detail::read_timer_ticks() - t0 >= budget) break;
                    }
                }
                ctx = fast_slot.exchange(nullptr, std::memory_order_acq_rel);
                if (!ctx) {
                    std::unique_lock<std::mutex> lock(mutex);
                    if (!stop && jobs.empty() && fast_slot.load(std::memory_order_acquire) == nullptr) {
                        sleeping.fetch_add(1, std::memory_order_seq_cst);
                        ready.wait(lock, [&] {
                            return stop || !jobs.empty() || fast_slot.load(std::memory_order_acquire) != nullptr;
                        });
                        sleeping.fetch_sub(1, std::memory_order_relaxed);
                    }
                    ctx = fast_slot.exchange(nullptr, std::memory_order_acq_rel);
                    if (!ctx) {
                        if (!jobs.empty()) {
                            ctx = jobs.front(); jobs.pop_front();
                            queue_count.fetch_sub(1, std::memory_order_relaxed);
                        } else if (stop) {
                            return;
                        } else {
                            continue;
                        }
                    }
                }
            }
            ctx->compute_start_ns = now_ns();
            compute_callback(ctx);
            ctx->compute_end_ns = now_ns();
            ctx->state.store(2, std::memory_order_seq_cst);
            if (ctx->waiter_sleeping.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> lock(ctx->mutex);
                ctx->ready.notify_one();
            }
        }
    }
    Executor() : worker(&Executor::run, this) {}
public:
    static Executor& instance() { static Executor value; return value; }
    ~Executor() {
        { std::lock_guard<std::mutex> lock(mutex); stop = true; }
        queue_count.fetch_add(1, std::memory_order_seq_cst);
        ready.notify_one();
        worker.join();
    }
    void submit(MXFP4MoEContext* ctx) {
        MXFP4MoEContext* expected = nullptr;
        if (fast_slot.compare_exchange_strong(expected, ctx, std::memory_order_acq_rel)) {
            if (sleeping.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> lock(mutex);
                ready.notify_one();
            }
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            jobs.push_back(ctx);
            queue_count.fetch_add(1, std::memory_order_seq_cst);
        }
        if (sleeping.load(std::memory_order_seq_cst) > 0) {
            ready.notify_one();
        }
    }
};

void start_callback(void* pointer) noexcept {
    auto* ctx = static_cast<MXFP4MoEContext*>(pointer);
    const int64_t t_sub = now_ns();
    if (ctx->in_flight) std::terminate();
    ctx->in_flight = true;
    ctx->submit_ns = t_sub;
    ctx->compute_start_ns = ctx->compute_end_ns = ctx->join_ns = 0;

    // Fast-path 100% cache hit: zero miss experts -> zero pinned outputs right on the
    // callback thread without waking Executor or entering QuaRotG32MoE.
    if (all_routes_masked(*ctx)) {
        zero_outputs(*ctx);
        ctx->compute_start_ns = t_sub;
        ctx->compute_end_ns = now_ns();
        ctx->state.store(2, std::memory_order_release);
        return;
    }
    ctx->state.store(1, std::memory_order_release);
    Executor::instance().submit(ctx);
}

void join_callback(void* pointer) noexcept {
    auto* ctx = static_cast<MXFP4MoEContext*>(pointer);
    const int64_t t_join = now_ns();
    if (!ctx->in_flight) std::terminate();

    const uint64_t budget = nanovllm::detail::spin_budget_ticks();
    if (ctx->state.load(std::memory_order_acquire) != 2 && budget > 0) {
        const uint64_t t0 = nanovllm::detail::read_timer_ticks();
        while (ctx->state.load(std::memory_order_acquire) != 2) {
            for (int k = 0; k < 64; ++k) {
                nanovllm::detail::cpu_pause();
                if (ctx->state.load(std::memory_order_acquire) == 2) break;
            }
            if (nanovllm::detail::read_timer_ticks() - t0 >= budget) break;
        }
    }
    if (ctx->state.load(std::memory_order_acquire) != 2) {
        std::unique_lock<std::mutex> lock(ctx->mutex);
        ctx->waiter_sleeping.fetch_add(1, std::memory_order_seq_cst);
        ctx->ready.wait(lock, [&] { return ctx->state.load(std::memory_order_acquire) == 2; });
        ctx->waiter_sleeping.fetch_sub(1, std::memory_order_relaxed);
    }
    ctx->join_ns = t_join;
    ctx->in_flight = false;
    ctx->state.store(0, std::memory_order_relaxed);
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
    const bool narrow_ok = (ctx->output_narrow.data != nullptr) && (out.scalar_type() == ctx->dtype);
    TORCH_CHECK(out.device().type() == c10::DeviceType::PrivateUse1 && out.is_contiguous() &&
                (out.scalar_type() == at::kFloat || narrow_ok) &&
                out.dim() == 2 && out.size(0) == ctx->m && out.size(1) == ctx->h,
                "MXFP4 NPU output must be contiguous FP32 or context dtype [M,H]");
    if (!ctx->m) return;
    const auto stream = c10_npu::getCurrentNPUStream(out.get_device()).stream();
    const Pinned& src = (out.scalar_type() == at::kFloat) ? ctx->output : ctx->output_narrow;
    TORCH_CHECK(aclrtMemcpyAsync(out.mutable_data_ptr(), out.nbytes(), src.data, src.size,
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
    // Ascend CANN NPUGraph capture requires ACL_CALLBACK_BLOCK on stream callbacks.
    const auto block_type = ACL_CALLBACK_BLOCK;
    TORCH_CHECK(aclrtLaunchCallback(start_callback, ctx.get(), block_type, stream) == ACL_SUCCESS, "MXFP4 async start launch failed");
}

void forward_wait(at::Tensor& out, const c10::intrusive_ptr<MXFP4MoEContext>& ctx) {
    if (ctx->m) {
        const auto stream = c10_npu::getCurrentNPUStream(out.get_device()).stream();
        TORCH_CHECK(aclrtLaunchCallback(join_callback, ctx.get(), ACL_CALLBACK_BLOCK, stream) == ACL_SUCCESS, "MXFP4 async join launch failed");
    }
    copy_output(out, ctx);
}
}  // namespace

void register_mxfp4_moe_npu(torch::Library& m) {
    m.class_<MXFP4MoEContext>("MXFP4MoEContext")
        .def(torch::init<c10::IValue, int64_t, int64_t, int64_t>())
        .def("timing", &MXFP4MoEContext::timing);
    m.def("mxfp4_moe_npu_out(Tensor x, Tensor ids, Tensor weights, __torch__.torch.classes.nanovllm.MXFP4MoEContext context, Tensor(a!) out) -> ()");
    static torch::Library device_impl(torch::Library::IMPL, "nanovllm", c10::DispatchKey::PrivateUse1, __FILE__, __LINE__);
    device_impl.impl("mxfp4_moe_npu_out", &forward_out);
    m.def("mxfp4_moe_npu_start(Tensor x, Tensor ids, Tensor weights, __torch__.torch.classes.nanovllm.MXFP4MoEContext context) -> ()");
    m.def("mxfp4_moe_npu_wait_out(Tensor(a!) out, __torch__.torch.classes.nanovllm.MXFP4MoEContext context) -> ()");
    device_impl.impl("mxfp4_moe_npu_start", &forward_start);
    device_impl.impl("mxfp4_moe_npu_wait_out", &forward_wait);
}
#endif
