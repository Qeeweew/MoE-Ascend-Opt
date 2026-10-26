// Independent DRAM read ceiling: pinned workers, local first-touch memory,
// verified page placement, and working sets much larger than each node's L3.
// No Torch/NPU dependency; bytes count reads only (no copy/store/RFO traffic).
#include <numa.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

std::vector<int> list(const std::string& text) {
    std::vector<int> result;
    std::stringstream input(text);
    for (std::string item; std::getline(input, item, ',');) result.push_back(std::stoi(item));
    return result;
}

struct Buffer {
    int node;
    size_t bytes;
    char* data;
    Buffer(int n, size_t size) : node(n), bytes(size), data(static_cast<char*>(numa_alloc_onnode(size, n))) {
        if (!data) throw std::runtime_error("NUMA allocation failed");
    }
    ~Buffer() { numa_free(data, bytes); }
    Buffer(const Buffer&) = delete;
};

// Sixteen 128-bit loads per 256 bytes, with no FP reduction or stores.
// Volatile assembly keeps every load even though the loaded registers are
// deliberately discarded. The only loop arithmetic advances the read pointer.
__attribute__((noinline)) void read_bytes(const char* input, size_t bytes) {
    const char* end = input + bytes;
    asm volatile(
        "1:\n"
        "ldp q0, q1, [%[p], #0]\n"
        "ldp q2, q3, [%[p], #32]\n"
        "ldp q4, q5, [%[p], #64]\n"
        "ldp q6, q7, [%[p], #96]\n"
        "ldp q16, q17, [%[p], #128]\n"
        "ldp q18, q19, [%[p], #160]\n"
        "ldp q20, q21, [%[p], #192]\n"
        "ldp q22, q23, [%[p], #224]\n"
        "add %[p], %[p], #256\n"
        "cmp %[p], %[end]\n"
        "b.lo 1b\n"
        : [p] "+r"(input)
        : [end] "r"(end)
        : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "cc", "memory");
}

std::vector<int> node_cpus(int node, const cpu_set_t& allowed) {
    auto* mask = numa_allocate_cpumask();
    if (numa_node_to_cpus(node, mask)) throw std::runtime_error("invalid NUMA node");
    std::vector<int> cpus;
    for (int i = 0; i < int(mask->size) && i < CPU_SETSIZE; ++i)
        if (numa_bitmask_isbitset(mask, i) && CPU_ISSET(i, &allowed)) cpus.push_back(i);
    numa_free_cpumask(mask);
    return cpus;
}

void verify_pages(const Buffer& buffer) {
    constexpr int count = 256;
    const size_t page_size = size_t(sysconf(_SC_PAGESIZE));
    const size_t pages = (buffer.bytes + page_size - 1) / page_size;
    std::vector<void*> samples(count);
    std::vector<int> status(count, -1);
    for (int j = 0; j < count; ++j)
        samples[j] = buffer.data + ((pages - 1) * j / (count - 1)) * page_size;
    if (numa_move_pages(0, count, samples.data(), nullptr, status.data(), 0))
        throw std::runtime_error(std::string("page placement query failed: ") + std::strerror(errno));
    for (int node : status)
        if (node != buffer.node) throw std::runtime_error("memory is not on requested NUMA node");
    std::cout << "{\"kind\":\"placement\",\"node\":" << buffer.node
              << ",\"sampled_pages\":" << count << ",\"local_pages\":" << count << "}" << std::endl;
}
}  // namespace

int main(int argc, char** argv) try {
    std::vector<int> nodes{0, 1, 2, 3};
    int threads = 20, warmup = 3, rounds = 9, passes = 3;
    size_t mib = 2048;
    for (int j = 1; j < argc; j += 2) {
        if (j + 1 == argc) throw std::invalid_argument("argument requires a value");
        const std::string arg = argv[j];
        if (arg == "--nodes") nodes = list(argv[j + 1]);
        else if (arg == "--threads") threads = std::stoi(argv[j + 1]);
        else if (arg == "--mib-per-node") mib = std::stoull(argv[j + 1]);
        else if (arg == "--warmup") warmup = std::stoi(argv[j + 1]);
        else if (arg == "--rounds") rounds = std::stoi(argv[j + 1]);
        else if (arg == "--passes") passes = std::stoi(argv[j + 1]);
        else throw std::invalid_argument("unknown benchmark argument");
    }
    if (numa_available() < 0 || nodes.empty() || threads <= 0 || mib == 0 ||
        warmup < 0 || rounds <= 0 || passes <= 0) throw std::invalid_argument("invalid benchmark configuration");
    auto sorted = nodes;
    std::sort(sorted.begin(), sorted.end());
    if (sorted[0] < 0 || sorted.back() > numa_max_node() ||
        std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
        throw std::invalid_argument("invalid/duplicate NUMA node");
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed)) throw std::runtime_error("affinity query failed");
    std::vector<int> cpus;
    for (int node : nodes) {
        auto local = node_cpus(node, allowed);
        if (int(local.size()) < threads) throw std::invalid_argument("insufficient allowed cores on NUMA node");
        cpus.insert(cpus.end(), local.begin(), local.begin() + threads);
    }
    const int workers = int(cpus.size());
    // Align each worker's disjoint range to 256 bytes; count actual bytes read.
    const size_t chunk = mib * 1024 * 1024 / size_t(threads) / 256 * 256;
    if (!chunk) throw std::invalid_argument("worker range is empty");
    const size_t bytes_per_node = chunk * threads;
    std::vector<std::unique_ptr<Buffer>> buffers;
    for (int node : nodes) buffers.emplace_back(std::make_unique<Buffer>(node, bytes_per_node));

    pthread_barrier_t start_barrier, done_barrier;
    pthread_barrier_init(&start_barrier, nullptr, workers + 1);
    pthread_barrier_init(&done_barrier, nullptr, workers + 1);
    std::atomic<bool> stop{false};
    std::atomic<int> affinity_errors{0};
    std::vector<std::thread> pool;
    pool.reserve(workers);
    for (int tid = 0; tid < workers; ++tid) pool.emplace_back([&, tid] {
        cpu_set_t mask;
        CPU_ZERO(&mask); CPU_SET(cpus[tid], &mask);
        if (pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask)) ++affinity_errors;
        char* data = buffers[tid / threads]->data + size_t(tid % threads) * chunk;
        // Writes fault every page in on its pinned owner before measurement.
        std::memset(data, (tid % 251) + 1, chunk);
        pthread_barrier_wait(&done_barrier);
        while (true) {
            pthread_barrier_wait(&start_barrier);
            if (stop.load(std::memory_order_acquire)) break;
            for (int pass = 0; pass < passes; ++pass) read_bytes(data, chunk);
            pthread_barrier_wait(&done_barrier);
        }
    });
    auto finish = [&] {
        stop.store(true, std::memory_order_release);
        pthread_barrier_wait(&start_barrier);
        for (auto& thread : pool) thread.join();
        pthread_barrier_destroy(&start_barrier);
        pthread_barrier_destroy(&done_barrier);
    };
    pthread_barrier_wait(&done_barrier);
    try {
        if (affinity_errors) throw std::runtime_error("worker CPU pinning failed");
        for (const auto& buffer : buffers) verify_pages(*buffer);
    } catch (...) { finish(); throw; }

    std::vector<double> seconds;
    for (int round = -warmup; round < rounds; ++round) {
        const auto begin = Clock::now();
        pthread_barrier_wait(&start_barrier);
        pthread_barrier_wait(&done_barrier);
        const double elapsed = std::chrono::duration<double>(Clock::now() - begin).count();
        if (round >= 0) seconds.push_back(elapsed / passes);
    }
    finish();
    std::sort(seconds.begin(), seconds.end());
    const size_t bytes = bytes_per_node * nodes.size();
    const double median = seconds[seconds.size() / 2];
    std::cout << "{\"kind\":\"pure_read\",\"nodes\":[";
    for (size_t j = 0; j < nodes.size(); ++j) std::cout << (j ? "," : "") << nodes[j];
    std::cout << "],\"threads_per_node\":" << threads << ",\"total_threads\":" << workers
              << ",\"bytes_per_node\":" << bytes_per_node << ",\"bytes_per_pass\":" << bytes
              << ",\"passes_per_round\":" << passes << ",\"rounds\":" << rounds
              << ",\"warmup_rounds\":" << warmup << ",\"median_ms\":" << median * 1000
              << ",\"median_GBps\":" << bytes / median / 1e9
              << ",\"median_GiBps\":" << bytes / median / (1024. * 1024 * 1024)
              << ",\"best_GBps\":" << bytes / seconds.front() / 1e9
              << ",\"worst_GBps\":" << bytes / seconds.back() / 1e9
              << ",\"cpu_ids\":[";
    for (size_t j = 0; j < cpus.size(); ++j) std::cout << (j ? "," : "") << cpus[j];
    std::cout << "],\"round_ms\":[";
    for (size_t j = 0; j < seconds.size(); ++j) std::cout << (j ? "," : "") << seconds[j] * 1000;
    std::cout << "]}" << std::endl;
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
