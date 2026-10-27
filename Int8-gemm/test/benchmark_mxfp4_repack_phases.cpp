// Input: benchmark_mxfp4_repack.py --dump-first-expert FILE. Allocation,
// optional zeroing and pack-only wall time are separated by joined phases.
// With the no-init allocator, page first-touch belongs to the pack phase.
#include "mxfp4_gemm.h"
#include "numa_threadpool.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>

using Clock = std::chrono::steady_clock;
struct Shard { mxfp4::PackedWeights gate, up, down; };

int main(int argc, char** argv) {
    if (argc < 2) throw std::invalid_argument("usage: benchmark_mxfp4_repack_phases INPUT [REPEATS=16] [WORKERS=20]");
    const int repeats = argc > 2 ? std::stoi(argv[2]) : 16;
    const int threads = argc > 3 ? std::stoi(argv[3]) : 20;
    if (repeats <= 0 || threads <= 0) throw std::invalid_argument("positive repeats/workers required");
    std::ifstream stream(argv[1], std::ios::binary);
    uint32_t h, inter;
    stream.read(reinterpret_cast<char*>(&h), 4);
    stream.read(reinterpret_cast<char*>(&inter), 4);
    if (!stream || !h || !inter || h % 32 || inter % 128) throw std::invalid_argument("invalid input dimensions");
    const size_t count = size_t(h) * inter;
    std::vector<uint8_t> w1(count / 2), s1(count / 32), w3(count / 2), s3(count / 32), w2(count / 2), s2(count / 32);
    for (auto* buffer : {&w1, &s1, &w3, &s3, &w2, &s2})
        stream.read(reinterpret_cast<char*>(buffer->data()), buffer->size());
    if (!stream) throw std::invalid_argument("truncated input");
    std::vector<std::shared_ptr<nanovllm::NumaNodeExecutor>> executors;
    for (int n = 0; n < 4; ++n) {
        executors.push_back(nanovllm::NumaExecutorManager::get(n));
        if (threads > executors.back()->pool->num_threads()) throw std::invalid_argument("worker count exceeds pool");
    }
    std::vector<double> alloc, pack;
    for (int repeat = 0; repeat < repeats; ++repeat) {
        std::vector<Shard> shards(4);
        std::vector<std::future<void>> futures;
        const auto start = Clock::now();
        for (int n = 0; n < 4; ++n) futures.push_back(executors[n]->launcher->submit([&, n] {
            shards[n].gate = mxfp4::allocate_packed_weights(inter / 4, h);
            shards[n].up = mxfp4::allocate_packed_weights(inter / 4, h);
            shards[n].down = mxfp4::allocate_packed_weights(h, inter / 4);
        }));
        for (auto& future : futures) future.get();
        const auto allocated = Clock::now();
        futures.clear();
        for (int n = 0; n < 4; ++n) futures.push_back(executors[n]->launcher->submit([&, n] {
            const int offset = n * (inter / 4);
            std::vector<uint8_t> safe(threads * 3);
            std::vector<std::exception_ptr> errors(threads);
            executors[n]->pool->execute_per_thread(threads, [&](int tid) {
                auto run = [&](mxfp4::PackedWeights& out, const uint8_t* w, const uint8_t* s, int ws, int ss) {
                    const size_t panels = (size_t(out.n) + 7) / 8;
                    return mxfp4::pack_weight_panels(out, w, s, ws, ss, panels * tid / threads, panels * (tid + 1) / threads);
                };
                try {
                    safe[tid * 3] = run(shards[n].gate, w1.data() + size_t(offset) * h / 2,
                                        s1.data() + size_t(offset) * h / 32, h / 2, h / 32);
                    safe[tid * 3 + 1] = run(shards[n].up, w3.data() + size_t(offset) * h / 2,
                                            s3.data() + size_t(offset) * h / 32, h / 2, h / 32);
                    safe[tid * 3 + 2] = run(shards[n].down, w2.data() + offset / 2,
                                            s2.data() + offset / 32, inter / 2, inter / 32);
                } catch (...) { errors[tid] = std::current_exception(); }
            });
            for (const auto& error : errors) if (error) std::rethrow_exception(error);
        }));
        for (auto& future : futures) future.get();
        const auto packed = Clock::now();
        alloc.push_back(std::chrono::duration<double, std::milli>(allocated - start).count());
        pack.push_back(std::chrono::duration<double, std::milli>(packed - allocated).count());
        std::cout << "{\"repeat\":" << repeat << ",\"allocate_zero_ms\":" << alloc.back()
                  << ",\"pack_only_ms\":" << pack.back() << "}\n";
    }
    std::sort(alloc.begin(), alloc.end());
    std::sort(pack.begin(), pack.end());
    std::cout << "{\"hidden\":" << h << ",\"intermediate\":" << inter << ",\"numa_nodes\":4,\"workers_per_node\":" << threads
              << ",\"median_allocate_zero_ms\":" << alloc[alloc.size() / 2]
              << ",\"median_pack_only_ms\":" << pack[pack.size() / 2]
              << ",\"note\":\"joined phase wall times include launcher/pool dispatch; frees and input I/O excluded\"}\n";
}
