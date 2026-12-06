#pragma once

#include <numa.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <linux/futex.h>
#include <sys/time.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>
#include <cstring>
#include <climits>
#include <new>

namespace nanovllm {

namespace detail {

inline int64_t read_env_int64(const char* name, int64_t def) {
    const char* s = std::getenv(name);
    if (!s || !*s) return def;
    errno = 0;
    char* end = nullptr;
    long long v = std::strtoll(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return def;
    return (int64_t)v;
}

inline void cpu_pause() noexcept {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
    asm volatile("pause" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

inline uint64_t read_timer_ticks() noexcept {
#if defined(__aarch64__)
    uint64_t v;
    asm volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
#else
    return static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}

inline uint64_t spin_budget_ticks() noexcept {
    static const uint64_t ticks = []() -> uint64_t {
        // Default 1500 us bridges NPU inter-layer attention/GDN gaps (~200-800 us)
        // without sleeping 80 workers into futex on every layer, while still going
        // idle promptly once a decode request completes.
        int64_t us = read_env_int64("NANOVLLM_SPIN_US", 1500);
        if (us <= 0) return 0;
#if defined(__aarch64__)
        uint64_t freq = 0;
        asm volatile("mrs %0, cntfrq_el0" : "=r"(freq));
        if (freq == 0) return 0;
        return (static_cast<uint64_t>(us) * freq) / 1000000ULL;
#else
        return static_cast<uint64_t>(us) * 1000ULL;
#endif
    }();
    return ticks;
}

// -------------------------
// Futex Helper for Linux (with adaptive short spin before kernel sleep)
// -------------------------
namespace FutexImpl {
    template <class T>
    inline bool spin_until_changed(std::atomic<T>& atom, T expected, uint64_t budget) noexcept {
        if (atom.load(std::memory_order_acquire) != expected) return true;
        if (budget == 0) return false;
        const uint64_t start = read_timer_ticks();
        for (;;) {
            for (int k = 0; k < 64; ++k) {
                cpu_pause();
                if (atom.load(std::memory_order_acquire) != expected) return true;
            }
            if (read_timer_ticks() - start >= budget) return false;
        }
    }

    inline void wait(std::atomic<uint32_t>& atom, uint32_t expected) {
        while (atom.load(std::memory_order_acquire) == expected) {
            syscall(SYS_futex, &atom, FUTEX_WAIT_PRIVATE, expected, NULL, NULL, 0);
        }
    }

    inline void wait(std::atomic<int>& atom, int expected) {
        while (atom.load(std::memory_order_acquire) == expected) {
            syscall(SYS_futex, &atom, FUTEX_WAIT_PRIVATE, expected, NULL, NULL, 0);
        }
    }

    // Dekker-synchronized spin-then-futex wait: producer only calls notify when sleeping > 0.
    template <class T>
    inline void wait_adaptive(std::atomic<T>& atom, T expected, std::atomic<int>& sleeping) noexcept {
        if (spin_until_changed(atom, expected, spin_budget_ticks())) return;
        while (atom.load(std::memory_order_acquire) == expected) {
            sleeping.fetch_add(1, std::memory_order_seq_cst);
            if (atom.load(std::memory_order_seq_cst) == expected) {
                syscall(SYS_futex, &atom, FUTEX_WAIT_PRIVATE, expected, NULL, NULL, 0);
            }
            sleeping.fetch_sub(1, std::memory_order_relaxed);
        }
    }

    inline void notify_one(std::atomic<uint32_t>& atom) {
        syscall(SYS_futex, &atom, FUTEX_WAKE_PRIVATE, 1, NULL, NULL, 0);
    }

    inline void notify_one(std::atomic<int>& atom) {
        syscall(SYS_futex, &atom, FUTEX_WAKE_PRIVATE, 1, NULL, NULL, 0);
    }

    inline void notify_all(std::atomic<uint32_t>& atom) {
        syscall(SYS_futex, &atom, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
    }
}

inline void bind_this_thread_to_node(int node) {
    (void)numa_run_on_node(node);
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    struct bitmask* bm = numa_allocate_cpumask();
    numa_node_to_cpus(node, bm);
    for (int cpu = 0; cpu < (int)bm->size; ++cpu) {
        if (numa_bitmask_isbitset(bm, cpu)) CPU_SET(cpu, &cpuset);
    }
    numa_free_cpumask(bm);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
}

// Pin worker/launcher to a dedicated physical CPU within `node` so CFS does not
// stack two workers onto the same core. slot >= 0 selects the slot-th CPU in the
// node; slot < 0 selects the last CPU in the node (reserved for launcher/executor).
inline void bind_this_thread_to_node_cpu(int node, int slot) {
    (void)numa_run_on_node(node);
    // Default to node-wide affinity (0) so Linux can route around any foreign process
    // sharing a single core on a multi-tenant host; set NANOVLLM_PIN_CORES=1 for strict
    // 1-to-1 physical core pinning on dedicated machines.
    if (read_env_int64("NANOVLLM_PIN_CORES", 0) == 0) {
        bind_this_thread_to_node(node);
        return;
    }
    struct bitmask* bm = numa_allocate_cpumask();
    numa_node_to_cpus(node, bm);
    std::vector<int> cpus;
    cpus.reserve(32);
    for (int cpu = 0; cpu < (int)bm->size; ++cpu) {
        if (numa_bitmask_isbitset(bm, cpu)) cpus.push_back(cpu);
    }
    numa_free_cpumask(bm);
    if (cpus.empty()) return;
    int chosen;
    if (slot < 0) {
        size_t back_off = size_t(-slot);
        chosen = (back_off <= cpus.size()) ? cpus[cpus.size() - back_off] : cpus.front();
    } else {
        chosen = cpus[size_t(slot) % cpus.size()];
    }
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(chosen, &cpuset);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
}

} // namespace detail

// -------------------------
// NumaThreadPool
// -------------------------
class NumaThreadPool {
public:
    enum class ExecutionMode {
        StaticBlock,  // Static block scheduling (parallel_for)
        Dynamic,      // Dynamic scheduling (parallel_for with grain)
        PerThread     // Direct thread-id based execution (execute_per_thread)
    };

    static constexpr size_t CACHE_LINE_SIZE = 64;

    struct alignas(CACHE_LINE_SIZE) ControlBlock {
        // 1. Worker wakeup generation + Dekker sleeping count
        alignas(CACHE_LINE_SIZE) std::atomic<uint32_t> gen_{0};
        alignas(CACHE_LINE_SIZE) std::atomic<int> sleeping_{0};

        // 2. Caller completion counter + Dekker waiter sleeping flag
        alignas(CACHE_LINE_SIZE) std::atomic<int> remaining_{0};
        alignas(CACHE_LINE_SIZE) std::atomic<int> waiter_sleeping_{0};

        // Startup barrier
        alignas(CACHE_LINE_SIZE) std::atomic<int> ready_{0};

        // 3. Dynamic work cursor
        alignas(CACHE_LINE_SIZE) std::atomic<int64_t> next_{0};

        // 4. Stop signal
        alignas(CACHE_LINE_SIZE) std::atomic<bool> stop_{false};

        // 5. Raw zero-allocation function pointers (caller stack lifetime)
        alignas(CACHE_LINE_SIZE) void (*raw_range_fn_)(void*, int64_t) = nullptr;
        void (*raw_per_thread_fn_)(void*, int) = nullptr;
        void* raw_ctx_ = nullptr;
        int64_t begin_ = 0;
        int64_t end_ = 0;
        int64_t grain_ = 0;
        ExecutionMode mode_ = ExecutionMode::StaticBlock;
        int active_threads_ = 0;

        // 6. Barrier support
        alignas(CACHE_LINE_SIZE) std::atomic<uint32_t> barrier_phase_{0};
        alignas(CACHE_LINE_SIZE) std::atomic<int> barrier_count_{0};
        alignas(CACHE_LINE_SIZE) std::atomic<int> barrier_sleeping_{0};
    };

    NumaThreadPool(int node, int num_threads)
        : node_(node), num_threads_(std::max(1, num_threads)) {
        void* raw_mem = numa_alloc_onnode(sizeof(ControlBlock), node_);
        if (!raw_mem) {
            throw std::runtime_error("Failed to allocate memory on NUMA node " + std::to_string(node_));
        }
        cb_ = new (raw_mem) ControlBlock();

        workers_.reserve((size_t)num_threads_);
        for (int tid = 0; tid < num_threads_; ++tid) {
            workers_.emplace_back([this, tid]() { worker_loop(tid); });
        }
        int ready;
        while ((ready = cb_->ready_.load(std::memory_order_acquire))
               < num_threads_) {
            detail::FutexImpl::wait(cb_->ready_, ready);
        }
    }

    ~NumaThreadPool() {
        cb_->stop_.store(true, std::memory_order_seq_cst);
        cb_->gen_.fetch_add(1, std::memory_order_seq_cst);
        detail::FutexImpl::notify_all(cb_->gen_);

        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }

        cb_->~ControlBlock();
        numa_free(cb_, sizeof(ControlBlock));
    }

    int node() const { return node_; }
    int num_threads() const { return num_threads_; }
    static NumaThreadPool* current_thread_pool() { return tls_pool_; }

    template <class F>
    void parallel_for(int64_t begin, int64_t end, F&& fn) {
        parallel_for_impl(begin, end, ExecutionMode::Dynamic, 1, std::forward<F>(fn));
    }

    template <class F>
    void parallel_for_static(int64_t begin, int64_t end, F&& fn) {
        parallel_for_impl(begin, end, ExecutionMode::StaticBlock, 0, std::forward<F>(fn));
    }

    template <class F>
    void parallel_for_dynamic(int64_t begin, int64_t end, int64_t grain, F&& fn) {
        parallel_for_impl(begin, end, ExecutionMode::Dynamic, grain, std::forward<F>(fn));
    }

    template <class F>
    void execute_per_thread(int num_threads, F&& fn) {
        if (num_threads <= 0 || num_threads > num_threads_) {
            throw std::runtime_error("Invalid num_threads: " + std::to_string(num_threads));
        }
        using Fn = std::remove_reference_t<F>;
        Fn* fn_ptr = &fn;
        auto trampoline = [](void* ctx, int tid) {
            (*static_cast<Fn*>(ctx))(tid);
        };

        std::lock_guard<std::mutex> lk(mu_dispatch_);

        cb_->raw_per_thread_fn_ = trampoline;
        cb_->raw_ctx_ = static_cast<void*>(fn_ptr);
        cb_->active_threads_ = num_threads;
        cb_->mode_ = ExecutionMode::PerThread;
        cb_->barrier_phase_.store(0, std::memory_order_relaxed);
        cb_->barrier_count_.store(0, std::memory_order_relaxed);
        cb_->barrier_sleeping_.store(0, std::memory_order_relaxed);
        cb_->remaining_.store(num_threads_, std::memory_order_release);

        cb_->gen_.fetch_add(1, std::memory_order_seq_cst);
        if (cb_->sleeping_.load(std::memory_order_seq_cst) > 0) {
            detail::FutexImpl::notify_all(cb_->gen_);
        }

        int rem;
        while ((rem = cb_->remaining_.load(std::memory_order_acquire)) > 0) {
            detail::FutexImpl::wait_adaptive(cb_->remaining_, rem, cb_->waiter_sleeping_);
        }

        cb_->mode_ = ExecutionMode::StaticBlock;
    }

    void barrier() {
        int tid = tls_tid_;
        if (tid < 0) return;
        if (tid >= cb_->active_threads_) return;

        uint32_t expected_phase = cb_->barrier_phase_.load(std::memory_order_acquire);
        int count = cb_->barrier_count_.fetch_add(1, std::memory_order_acq_rel) + 1;

        if (count == cb_->active_threads_) {
            cb_->barrier_count_.store(0, std::memory_order_release);
            cb_->barrier_phase_.fetch_add(1, std::memory_order_seq_cst);
            if (cb_->barrier_sleeping_.load(std::memory_order_seq_cst) > 0) {
                detail::FutexImpl::notify_all(cb_->barrier_phase_);
            }
        } else {
            detail::FutexImpl::wait_adaptive(cb_->barrier_phase_, expected_phase, cb_->barrier_sleeping_);
        }
    }

    static int cpu_count_in_node(int node) {
        struct bitmask* bm = numa_allocate_cpumask();
        numa_node_to_cpus(node, bm);
        int cnt = 0;
        for (int cpu = 0; cpu < (int)bm->size; ++cpu) {
            if (numa_bitmask_isbitset(bm, cpu)) cnt++;
        }
        numa_free_cpumask(bm);
        return cnt > 0 ? cnt : 1;
    }

private:
    bool is_worker_thread() const {
        return tls_pool_ == this;
    }

    template <class F>
    void parallel_for_impl(int64_t begin, int64_t end, ExecutionMode mode, int64_t grain, F&& fn) {
        if (end <= begin) return;

        if (end - begin == 1) {
            fn(begin);
            return;
        }

        if (is_worker_thread()) {
            for (int64_t i = begin; i < end; ++i) fn(i);
            return;
        }

        using Fn = std::remove_reference_t<F>;
        Fn* fn_ptr = &fn;
        auto trampoline = [](void* ctx, int64_t idx) {
            (*static_cast<Fn*>(ctx))(idx);
        };

        std::lock_guard<std::mutex> lk(mu_dispatch_);

        cb_->raw_range_fn_ = trampoline;
        cb_->raw_ctx_ = static_cast<void*>(fn_ptr);
        cb_->begin_ = begin;
        cb_->end_ = end;
        cb_->grain_ = (mode == ExecutionMode::Dynamic ? std::max<int64_t>(1, grain) : 0);
        cb_->next_.store(begin, std::memory_order_relaxed);
        cb_->mode_ = mode;
        cb_->remaining_.store(num_threads_, std::memory_order_release);

        cb_->gen_.fetch_add(1, std::memory_order_seq_cst);
        if (cb_->sleeping_.load(std::memory_order_seq_cst) > 0) {
            detail::FutexImpl::notify_all(cb_->gen_);
        }

        int rem;
        while ((rem = cb_->remaining_.load(std::memory_order_acquire)) > 0) {
            detail::FutexImpl::wait_adaptive(cb_->remaining_, rem, cb_->waiter_sleeping_);
        }
    }

    void worker_loop(int tid) {
        detail::bind_this_thread_to_node_cpu(node_, tid);
        tls_pool_ = this;
        tls_tid_ = tid;

        uint32_t my_gen = cb_->gen_.load(std::memory_order_acquire);
        if (cb_->ready_.fetch_add(1, std::memory_order_acq_rel) + 1
                == num_threads_) {
            detail::FutexImpl::notify_one(cb_->ready_);
        }

        while (true) {
            detail::FutexImpl::wait_adaptive(cb_->gen_, my_gen, cb_->sleeping_);

            if (cb_->stop_.load(std::memory_order_acquire)) return;

            uint32_t current_gen = cb_->gen_.load(std::memory_order_acquire);
            if (current_gen == my_gen) continue;
            my_gen = current_gen;

            const ExecutionMode mode = cb_->mode_;

            if (mode == ExecutionMode::PerThread) {
                if (tid < cb_->active_threads_) {
                    cb_->raw_per_thread_fn_(cb_->raw_ctx_, tid);
                }
                if (cb_->remaining_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
                    if (cb_->waiter_sleeping_.load(std::memory_order_seq_cst) > 0) {
                        detail::FutexImpl::notify_one(cb_->remaining_);
                    }
                }
                continue;
            }

            auto fn_local = cb_->raw_range_fn_;
            void* ctx_local = cb_->raw_ctx_;
            int64_t begin = cb_->begin_;
            int64_t end = cb_->end_;
            int64_t grain = cb_->grain_;

            if (mode == ExecutionMode::StaticBlock) {
                const int T = num_threads_;
                const int64_t n = end - begin;
                const int64_t chunk = (n + T - 1) / T;
                const int64_t s = begin + (int64_t)tid * chunk;
                const int64_t e = std::min(end, s + chunk);
                for (int64_t i = s; i < e; ++i) fn_local(ctx_local, i);
            } else {
                while (true) {
                    int64_t s = cb_->next_.fetch_add(grain, std::memory_order_relaxed);
                    if (s >= end) break;
                    int64_t e = std::min(end, s + grain);
                    for (int64_t i = s; i < e; ++i) fn_local(ctx_local, i);
                }
            }

            if (cb_->remaining_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
                if (cb_->waiter_sleeping_.load(std::memory_order_seq_cst) > 0) {
                    detail::FutexImpl::notify_one(cb_->remaining_);
                }
            }
        }
    }

private:
    int node_;
    int num_threads_;
    std::vector<std::thread> workers_;
    std::mutex mu_dispatch_;

    ControlBlock* cb_ = nullptr;

    static inline thread_local NumaThreadPool* tls_pool_ = nullptr;
    static inline thread_local int tls_tid_ = -1;
};

// -------------------------
// NumaLauncher
// -------------------------
class NumaLauncher {
public:
    struct RawJob {
        void (*fn)(void*) = nullptr;
        void* ctx = nullptr;
    };
    static constexpr size_t CACHE_LINE_SIZE = 64;

    struct alignas(CACHE_LINE_SIZE) LaunchState {
        alignas(CACHE_LINE_SIZE) std::atomic<uint32_t> signal_{0};
        alignas(CACHE_LINE_SIZE) std::atomic<int> sleeping_{0};
        alignas(CACHE_LINE_SIZE) std::atomic<bool> stop_{false};
    };

    explicit NumaLauncher(int node) : node_(node) {
        void* raw = numa_alloc_onnode(sizeof(LaunchState), node_);
        if (!raw) throw std::runtime_error("NumaLauncher alloc failed");
        state_ = new (raw) LaunchState();

        th_ = std::thread([this]() { loop(); });
    }

    ~NumaLauncher() {
        state_->stop_.store(true, std::memory_order_seq_cst);
        state_->signal_.fetch_add(1, std::memory_order_seq_cst);
        detail::FutexImpl::notify_one(state_->signal_);

        if (th_.joinable()) th_.join();

        state_->~LaunchState();
        numa_free(state_, sizeof(LaunchState));
    }

    int node() const { return node_; }

    void submit_raw(void (*fn)(void*), void* ctx) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            q_.push_back({fn, ctx});
        }
        state_->signal_.fetch_add(1, std::memory_order_seq_cst);
        if (state_->sleeping_.load(std::memory_order_seq_cst) > 0) {
            detail::FutexImpl::notify_one(state_->signal_);
        }
    }

    template <class F>
    auto submit(F&& f) -> std::future<std::invoke_result_t<F>> {
        using R = std::invoke_result_t<F>;
        auto* task_ptr = new std::packaged_task<R()>(std::forward<F>(f));
        auto fut = task_ptr->get_future();
        submit_raw(
            [](void* p) {
                auto* t = static_cast<std::packaged_task<R()>*>(p);
                (*t)();
                delete t;
            },
            task_ptr);
        return fut;
    }

private:
    void loop() {
        detail::bind_this_thread_to_node_cpu(node_, -1);

        uint32_t last_signal = state_->signal_.load(std::memory_order_acquire);

        while (true) {
            RawJob job{};
            bool has_job = false;

            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!q_.empty()) {
                    job = q_.front();
                    q_.pop_front();
                    has_job = true;
                } else if (state_->stop_.load(std::memory_order_acquire)) {
                    return;
                }
            }

            if (has_job) {
                job.fn(job.ctx);
            } else {
                detail::FutexImpl::wait_adaptive(state_->signal_, last_signal, state_->sleeping_);
                last_signal = state_->signal_.load(std::memory_order_acquire);
            }
        }
    }

private:
    int node_;
    std::mutex mu_;
    std::deque<RawJob> q_;
    std::thread th_;

    LaunchState* state_ = nullptr;
};

// -------------------------
// Combined executor per node
// -------------------------
struct NumaNodeExecutor {
    std::shared_ptr<NumaThreadPool> pool;
    std::shared_ptr<NumaLauncher> launcher;
};

class NumaExecutorManager {
public:
    static std::shared_ptr<NumaNodeExecutor> get(int node) {
        if (numa_available() == -1) throw std::runtime_error("libnuma not available");

        std::lock_guard<std::mutex> lk(mu());
        auto& mp = execs();

        auto it = mp.find(node);
        if (it != mp.end()) return it->second;

        int threads = threads_per_node_from_env(node);
        auto exec = std::make_shared<NumaNodeExecutor>();
        exec->pool = std::make_shared<NumaThreadPool>(node, threads);
        exec->launcher = std::make_shared<NumaLauncher>(node);

        mp[node] = exec;
        return exec;
    }

private:
    static int threads_per_node_from_env(int node) {
        const int cpus = NumaThreadPool::cpu_count_in_node(node);
        int64_t v = detail::read_env_int64("NANOVLLM_TP_THREADS_PER_NODE", 0);
        if (v <= 0) return cpus > 4 ? cpus - 4 : cpus;
        if (v > cpus) v = cpus;
        return (int)v;
    }

    static std::mutex& mu() {
        static std::mutex m;
        return m;
    }

    static std::unordered_map<int, std::shared_ptr<NumaNodeExecutor>>& execs() {
        static std::unordered_map<int, std::shared_ptr<NumaNodeExecutor>> mp;
        return mp;
    }
};

} // namespace nanovllm
