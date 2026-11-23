#pragma once
#include "moe_types.h"
#include "numa_threadpool.h"
#include <algorithm>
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

// Workers share the persistent pools with MXFP4. Propagate any exception
// only after joining every submitted launcher, including a partial submit.
template<class Nodes, class F>
void on_nodes(const Nodes& nodes, F&& work) {
    std::vector<std::future<void>> jobs;
    jobs.reserve(nodes.size());
    std::exception_ptr error;
    try {
        for (size_t n = 0; n < nodes.size(); ++n)
            jobs.push_back(nodes[n].executor->launcher->submit([&, n] { work(n, nodes[n]); }));
    } catch (...) { error = std::current_exception(); }
    for (auto& job : jobs) {
        try { job.get(); } catch (...) { if (!error) error = std::current_exception(); }
    }
    if (error) std::rethrow_exception(error);
}

}  // namespace cpu_moe
