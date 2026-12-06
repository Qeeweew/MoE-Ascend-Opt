#pragma once
#include "moe_types.h"
#include "numa_threadpool.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <exception>
#include <unordered_set>

namespace cpu_moe {

struct Shard {
    int id, offset, width, threads;
    std::shared_ptr<nanovllm::NumaNodeExecutor> executor;
};

inline std::vector<Shard> make_shards(MoeConfig& config) {
    const int groups = config.intermediate / 32;
    const int available = numa_max_node() + 1;
    if (config.nodes.empty())
        for (int n = 0; n < std::min(config.tp_size, available); ++n) config.nodes.push_back(n);
    if (config.nodes.size() > size_t(groups)) config.nodes.resize(groups);
    config.tp_size = int(config.nodes.size());
    std::vector<Shard> shards;
    std::unordered_set<int> seen;
    int offset = 0;
    for (int j = 0; j < config.tp_size; ++j) {
        int id = config.nodes[j];
        if (id < 0 || id >= available || !seen.insert(id).second)
            throw std::invalid_argument("invalid/duplicate MoE NUMA node");
        int width = 32 * (groups / config.tp_size + (j < groups % config.tp_size));
        auto exec = nanovllm::NumaExecutorManager::get(id);
        int threads = std::min(config.threads_per_node ? config.threads_per_node : 20,
                               exec->pool->num_threads());
        shards.push_back({id, offset, width, threads, std::move(exec)});
        offset += width;
    }
    return shards;
}

// Zero-allocation parallel NUMA node fan-out with lifetime-safe adaptive spin completion.
// Uses a single atomic word (count | SLEEP_BIT) so on the fast path the last worker
// never touches SharedState again after fetch_sub(1), while on the slow path a
// thread_local persistent SharedState + notifying flag guarantees zero use-after-free.
template<class Nodes, class F>
void on_nodes(const Nodes& nodes, F&& work) {
    const size_t count = nodes.size();
    if (count == 0) return;

    static constexpr uint32_t kSleepBit = 1u << 30;
    static constexpr uint32_t kCountMask = kSleepBit - 1u;

    struct SharedState {
        alignas(64) std::atomic<uint32_t> word{0};
        alignas(64) std::atomic<int> notifying{0};
    };
    static thread_local SharedState tls_state;

    using WorkFn = std::remove_reference_t<F>;
    struct Task {
        const Nodes* nodes;
        WorkFn* work;
        size_t index;
        SharedState* state;
        std::exception_ptr error;
    };

    tls_state.notifying.store(0, std::memory_order_relaxed);
    tls_state.word.store(static_cast<uint32_t>(count), std::memory_order_release);

    std::array<Task, 16> stack_tasks;
    std::vector<Task> heap_tasks;
    Task* tasks = stack_tasks.data();
    if (count > stack_tasks.size()) {
        heap_tasks.resize(count);
        tasks = heap_tasks.data();
    }

    auto run_task = [](void* p) {
        auto* t = static_cast<Task*>(p);
        try {
            (*(t->work))(t->index, (*(t->nodes))[t->index]);
        } catch (...) {
            t->error = std::current_exception();
        }
        SharedState* st = t->state;
        const uint32_t prev = st->word.fetch_sub(1u, std::memory_order_acq_rel);
        if ((prev & kCountMask) == 1u && (prev & kSleepBit) != 0u) {
            nanovllm::detail::FutexImpl::notify_one(st->word);
            st->notifying.store(0, std::memory_order_release);
        }
    };

    size_t submitted = 0;
    std::exception_ptr submit_error;
    try {
        for (size_t n = 0; n < count; ++n) {
            tasks[n] = {&nodes, &work, n, &tls_state, nullptr};
            nodes[n].executor->launcher->submit_raw(run_task, &tasks[n]);
            ++submitted;
        }
    } catch (...) {
        submit_error = std::current_exception();
        const uint32_t unsubmitted = static_cast<uint32_t>(count - submitted);
        if (unsubmitted > 0) tls_state.word.fetch_sub(unsubmitted, std::memory_order_acq_rel);
    }

    // Fast path: spin briefly until remaining count drops to 0.
    const uint64_t budget = nanovllm::detail::spin_budget_ticks();
    if (budget > 0 && (tls_state.word.load(std::memory_order_acquire) & kCountMask) != 0u) {
        const uint64_t t0 = nanovllm::detail::read_timer_ticks();
        while ((tls_state.word.load(std::memory_order_acquire) & kCountMask) != 0u) {
            for (int k = 0; k < 64; ++k) {
                nanovllm::detail::cpu_pause();
                if ((tls_state.word.load(std::memory_order_acquire) & kCountMask) == 0u) break;
            }
            if (nanovllm::detail::read_timer_ticks() - t0 >= budget) break;
        }
    }

    // Slow path: arm sleep bit and wait in futex if still unfinished.
    if ((tls_state.word.load(std::memory_order_acquire) & kCountMask) != 0u) {
        tls_state.notifying.store(1, std::memory_order_relaxed);
        uint32_t prev = tls_state.word.fetch_or(kSleepBit, std::memory_order_acq_rel);
        if ((prev & kCountMask) == 0u) {
            // Finished before sleep bit was armed; last worker did not see kSleepBit.
            tls_state.notifying.store(0, std::memory_order_relaxed);
        } else {
            uint32_t cur;
            while (((cur = tls_state.word.load(std::memory_order_acquire)) & kCountMask) != 0u) {
                syscall(SYS_futex, &tls_state.word, FUTEX_WAIT_PRIVATE, cur, NULL, NULL, 0);
            }
            // Wait until the last worker finishes notify_one before reusing tls_state.
            while (tls_state.notifying.load(std::memory_order_acquire) != 0) {
                nanovllm::detail::cpu_pause();
            }
        }
    }

    if (submit_error) std::rethrow_exception(submit_error);
    for (size_t n = 0; n < submitted; ++n) {
        if (tasks[n].error) std::rethrow_exception(tasks[n].error);
    }
}

}  // namespace cpu_moe
