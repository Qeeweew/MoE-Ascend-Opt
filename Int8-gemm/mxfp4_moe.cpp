#include "mxfp4_moe.h"
#include "mxfp4_gemm.h"
#include "numa_threadpool.h"

#include <arm_neon.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <future>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <sstream>
#include <unordered_set>

namespace mxfp4 {
namespace {
constexpr int column_tile = 64;
constexpr int row_tile = 32;
constexpr int default_threads_per_node = 20;

struct Expert { PackedWeights gate, up, down; bool loaded = false; };
struct Route { int token, slot; };
struct Active {
    int expert;
    std::vector<Route> routes;
    PackedActivations input;
};
struct NodeWork {
    std::vector<PackedActivations> hidden;
    std::vector<float> output;
};
struct Workspace {
    std::vector<int8_t> input_q;
    std::vector<float> input_d;
    std::vector<Active> active;
    std::vector<NodeWork> nodes;
};
thread_local Workspace workspace;

bool finite(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits & 0x7f800000u) != 0x7f800000u;
}

float32x4_t bf16_round(float32x4_t x) {
    auto bits = vreinterpretq_u32_f32(x);
    auto odd = vandq_u32(vshrq_n_u32(bits, 16), vdupq_n_u32(1));
    bits = vaddq_u32(bits, vaddq_u32(vdupq_n_u32(0x7fff), odd));
    return vreinterpretq_f32_u32(vandq_u32(bits, vdupq_n_u32(0xffff0000u)));
}

// Range-reduced NEON exponential, same polynomial as the existing CPU SiLU.
// Sigmoid is evaluated on abs(gate) so the exponential argument is <=0.
float32x4_t exp_negative(float32x4_t x) {
    x = vmaxq_f32(x, vdupq_n_f32(-80.f));
    const auto r = vdupq_n_f32(0x1.8p23f);
    const auto z = vfmaq_n_f32(r, x, 0x1.715476p+0f);
    const auto n = vsubq_f32(z, r);
    auto b = vfmsq_n_f32(x, n, 0x1.62e4p-1f);
    b = vfmsq_n_f32(b, n, 0x1.7f7d1cp-20f);
    const auto e = vshlq_n_u32(vreinterpretq_u32_f32(z), 23);
    const auto k = vreinterpretq_f32_u32(vaddq_u32(e, vdupq_n_u32(0x3f800000)));
    const auto u = vmulq_f32(b, b);
    const auto p0 = vfmaq_n_f32(vdupq_n_f32(0x1.fffdb6p-2f), b, 0x1.555e66p-3f);
    const auto p1 = vfmaq_n_f32(vdupq_n_f32(0x1.573e2ep-5f), b, 0x1.0e4020p-7f);
    const auto j = vfmaq_f32(vmulq_n_f32(b, 0x1.ffffecp-1f), vfmaq_f32(p0, p1, u), u);
    return vfmaq_f32(k, j, k);
}

void activate_quantize(const float* gate, const float* up, int rows, int cols,
                       int row_begin, int column_begin, float limit, bool bf16,
                       PackedActivations& hidden) {
    alignas(16) float values[32];
    alignas(16) int8_t q[32];
    const auto one = vdupq_n_f32(1);
    for (int r = 0; r < rows; ++r)
        for (int g = 0; g < cols; g += 32) {
            for (int j = 0; j < 32; j += 4) {
                auto a = vld1q_f32(gate + size_t(r) * cols + g + j);
                auto b = vld1q_f32(up + size_t(r) * cols + g + j);
                if (bf16) { a = bf16_round(a); b = bf16_round(b); }
                if (limit > 0) {
                    a = vminq_f32(a, vdupq_n_f32(limit));
                    b = vmaxq_f32(vminq_f32(b, vdupq_n_f32(limit)), vdupq_n_f32(-limit));
                }
                const auto e = exp_negative(vnegq_f32(vabsq_f32(a)));
                const auto sigmoid = vdivq_f32(vbslq_f32(vcltq_f32(a, vdupq_n_f32(0)), e, one), vaddq_f32(one, e));
                auto result = vmulq_f32(vmulq_f32(a, sigmoid), b);
                if (bf16) result = bf16_round(result);
                vst1q_f32(values + j, result);
            }
            float d;
            quantize_block32(values, q, &d);
            store_activation_block(hidden, row_begin + r, (column_begin + g) / 32, q, d);
        }
}

struct GateJob { int active, row, rows, column, columns; };
}  // namespace

struct MoE::Impl {
    struct Node {
        int id, offset, width, threads;
        std::shared_ptr<nanovllm::NumaNodeExecutor> executor;
        std::vector<Expert> experts;
    };
    MoeConfig config;
    int local_i;
    std::vector<Node> nodes;
    mutable std::mutex mutex;

    explicit Impl(MoeConfig c) : config(std::move(c)) {
        if (config.experts <= 0 || config.hidden <= 0 || config.hidden % 32 ||
            config.tp_size <= 0 || config.intermediate <= 0 || config.intermediate % 32 ||
            config.threads_per_node < 0 || !finite(config.swiglu_limit))
            throw std::invalid_argument("invalid MXFP4 MoE dimensions/TP: each intermediate shard must align to 32");
        local_i = config.intermediate;
        const int available = numa_max_node() + 1;
        if (config.nodes.empty())
            for (int n = 0; n < std::min(config.tp_size, available); ++n) config.nodes.push_back(n);
        if (config.nodes.size() > size_t(local_i / 32)) config.nodes.resize(local_i / 32);
        config.tp_size = int(config.nodes.size());
        std::unordered_set<int> seen;
        int offset = 0;
        for (size_t j = 0; j < config.nodes.size(); ++j) {
            const int id = config.nodes[j];
            if (id < 0 || id >= available || !seen.insert(id).second)
                throw std::invalid_argument("invalid/duplicate MXFP4 NUMA node");
            const int groups = local_i / 32 / int(config.nodes.size()) + (int(j) < local_i / 32 % int(config.nodes.size()));
            auto exec = nanovllm::NumaExecutorManager::get(id);
            int requested_threads = config.threads_per_node;
            if (requested_threads == 0) requested_threads = default_threads_per_node;
            const int threads = std::min(requested_threads, exec->pool->num_threads());
            nodes.push_back({id, offset, groups * 32, threads, std::move(exec), std::vector<Expert>(config.experts)});
            offset += groups * 32;
        }
    }

    void run_node(size_t index, int m, const float* weights, int topk, Workspace& ws) const {
        const auto& node = nodes[index];
        auto& work = ws.nodes[index];
        auto& pool = *node.executor->pool;
        const int threads = node.threads;
        const int h = config.hidden, inter = node.width;
        work.output.resize(size_t(m) * h);
        work.hidden.resize(ws.active.size());
        std::vector<GateJob> jobs;
        for (size_t a = 0; a < ws.active.size(); ++a) {
            const int count = int(ws.active[a].routes.size());
            resize_activations(work.hidden[a], count, inter);
            const int columns_per_job = count <= 4 ? 32 : column_tile;
            for (int row = 0; row < count; row += row_tile)
                for (int col = 0; col < inter; col += columns_per_job)
                    jobs.push_back({int(a), row, std::min(row_tile, count - row), col, std::min(columns_per_job, inter - col)});
        }
        // A verify batch often mixes one-row experts with experts shared by
        // several tokens. Contiguous equal-count ranges then leave whole
        // workers on the expensive experts while others wait at the barrier.
        // Stripe unequal tiles across workers; keep contiguous streaming for
        // uniform tiles (ordinary decode and regular large batches).
        const bool unequal_tiles = !jobs.empty() && std::any_of(
            jobs.begin(), jobs.end(), [&](const GateJob& job) {
                return job.rows != jobs.front().rows || job.columns != jobs.front().columns;
            });
        pool.execute_per_thread(threads, [&](int tid) {
            alignas(64) float gate[row_tile * column_tile], up[row_tile * column_tile];
            const size_t begin = unequal_tiles ? size_t(tid) : jobs.size() * tid / threads;
            const size_t end = unequal_tiles ? jobs.size() : jobs.size() * (tid + 1) / threads;
            const size_t step = unequal_tiles ? size_t(threads) : 1;
            for (size_t job = begin; job < end; job += step) {
                const auto& task = jobs[job];
                const auto& active = ws.active[task.active];
                const auto& expert = node.experts[active.expert];
                const auto* aq = active.input.values.data() + size_t(task.row) * h;
                const auto* ad = active.input.scales.data() + size_t(task.row) * (h / 32);
                gemm_view(task.rows, task.columns, h, aq, ad, expert.gate, task.column, gate, task.columns);
                gemm_view(task.rows, task.columns, h, aq, ad, expert.up, task.column, up, task.columns);
                activate_quantize(gate, up, task.rows, task.columns, task.row, task.column,
                                  config.swiglu_limit, config.bf16_handoff, work.hidden[task.active]);
            }
            pool.barrier();
            // A column task owns the output for every token, so weighted scatter
            // is race-free and needs neither atomics nor a [M,topk,H] buffer.
            alignas(64) float down[row_tile * column_tile];
            const int tiles = (h + column_tile - 1) / column_tile;
            for (int tile = tid; tile < tiles; tile += threads) {
                const int col = tile * column_tile, cols = std::min(column_tile, h - col);
                for (int r = 0; r < m; ++r) std::fill_n(work.output.data() + size_t(r) * h + col, cols, 0.f);
                for (size_t a = 0; a < ws.active.size(); ++a) {
                    const auto& active = ws.active[a];
                    const auto& expert = node.experts[active.expert];
                    const auto& hidden = work.hidden[a];
                    for (int row = 0; row < hidden.m; row += row_tile) {
                        const int rows = std::min(row_tile, hidden.m - row);
                        gemm_view(rows, cols, inter, hidden.values.data() + size_t(row) * inter,
                                   hidden.scales.data() + size_t(row) * (inter / 32), expert.down, col, down, cols);
                        for (int r = 0; r < rows; ++r) {
                            const Route route = active.routes[row + r];
                            float* out = work.output.data() + size_t(route.token) * h + col;
                            const float w = weights[size_t(route.token) * topk + route.slot];
                            for (int j = 0; j < cols; j += 4)
                                vst1q_f32(out + j, vfmaq_n_f32(vld1q_f32(out + j), vld1q_f32(down + r * cols + j), w));
                        }
                    }
                }
            }
        });
    }
};

MoE::MoE(MoeConfig config) : impl_(std::make_unique<Impl>(std::move(config))) {}
MoE::~MoE() = default;
const MoeConfig& MoE::config() const { return impl_->config; }

void MoE::load_expert(int e, const uint8_t* w1, const uint8_t* s1,
                      const uint8_t* w3, const uint8_t* s3, const uint8_t* w2, const uint8_t* s2) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (e < 0 || e >= config().experts || !w1 || !s1 || !w3 || !s3 || !w2 || !s2)
        throw std::invalid_argument("invalid MXFP4 expert load");
    std::vector<std::future<void>> futures;
    std::vector<Expert> staged(impl_->nodes.size());
    for (size_t index = 0; index < impl_->nodes.size(); ++index) {
        auto* dest = &impl_->nodes[index];
        futures.push_back(dest->executor->launcher->submit([&, dest, index] {
            auto& packed = staged[index];
            const int h = config().hidden, threads = dest->threads;
            // Allocate on the shard launcher; worker writes first-touch pages.
            packed.gate = allocate_packed_weights(dest->width, h);
            packed.up = allocate_packed_weights(dest->width, h);
            packed.down = allocate_packed_weights(h, dest->width);
            std::vector<uint8_t> gate_safe(threads), up_safe(threads), down_safe(threads);
            std::vector<std::exception_ptr> errors(threads);
            dest->executor->pool->execute_per_thread(threads, [&](int tid) {
                // Each matrix has a different K, so split each one's panels
                // across every worker rather than concatenating panel jobs.
                auto pack = [&](PackedWeights& out, const uint8_t* w, const uint8_t* s,
                                int value_stride, int scale_stride) {
                    const size_t panels = (size_t(out.n) + 7) / 8;
                    return pack_weight_panels(out, w, s, value_stride, scale_stride,
                                              panels * tid / threads, panels * (tid + 1) / threads);
                };
                // Exceptions must not escape a persistent pool worker.
                try {
                    gate_safe[tid] = pack(packed.gate, w1 + size_t(dest->offset) * (h / 2),
                                          s1 + size_t(dest->offset) * (h / 32), h / 2, h / 32);
                    up_safe[tid] = pack(packed.up, w3 + size_t(dest->offset) * (h / 2),
                                        s3 + size_t(dest->offset) * (h / 32), h / 2, h / 32);
                    down_safe[tid] = pack(packed.down, w2 + dest->offset / 2, s2 + dest->offset / 32,
                                          impl_->local_i / 2, impl_->local_i / 32);
                } catch (...) { errors[tid] = std::current_exception(); }
            });
            for (const auto& error : errors) if (error) std::rethrow_exception(error);
            auto all_safe = [](const std::vector<uint8_t>& flags) {
                return std::all_of(flags.begin(), flags.end(), [](uint8_t flag) { return flag != 0; });
            };
            packed.gate.biased_dot_safe = all_safe(gate_safe);
            packed.up.biased_dot_safe = all_safe(up_safe);
            packed.down.biased_dot_safe = all_safe(down_safe);
            packed.loaded = true;
        }));
    }
    // Drain every launcher even when one throws: lambdas reference these inputs.
    std::exception_ptr error;
    for (auto& future : futures) { try { future.get(); } catch (...) { if (!error) error = std::current_exception(); } }
    if (error) std::rethrow_exception(error);
    // Failed loads leave all previous NUMA shards intact.
    for (size_t index = 0; index < impl_->nodes.size(); ++index)
        impl_->nodes[index].experts[e] = std::move(staged[index]);
}

MoeStats MoE::forward(int m, int topk, const float* x, const int32_t* ids, const float* weights, float* out) const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (m < 0 || topk <= 0 || (m && (!x || !ids || !weights || !out)))
        throw std::invalid_argument("invalid MXFP4 MoE input");
    const auto start = std::chrono::steady_clock::now();
    const int h = config().hidden;
    auto& ws = workspace;
    std::vector<std::vector<Route>> routes(config().experts);
    for (int r = 0; r < m; ++r)
        for (int j = 0; j < topk; ++j) {
            const int e = ids[size_t(r) * topk + j];
            if (e == -1) continue;
            if (e < 0 || e >= config().experts || !finite(weights[size_t(r) * topk + j])) {
                std::ostringstream message;
                message << "invalid MXFP4 route/weight: row=" << r << " slot=" << j
                        << " expert=" << e << " weight=" << weights[size_t(r) * topk + j]
                        << " rows=" << m << " topk=" << topk << " experts=" << config().experts;
                throw std::invalid_argument(message.str());
            }
            for (const auto& node : impl_->nodes) if (!node.experts[e].loaded)
                throw std::invalid_argument("routed MXFP4 expert is not loaded");
            routes[e].push_back({r, j});
        }
    size_t active_count = 0;
    for (const auto& r : routes) active_count += !r.empty();
    ws.active.resize(active_count);
    ws.input_q.resize(size_t(m) * h);
    ws.input_d.resize(size_t(m) * (h / 32));
    auto quantize_row = [&](int64_t r) {
            for (int g = 0; g < h / 32; ++g)
                quantize_block32(x + size_t(r) * h + g * 32,
                    ws.input_q.data() + size_t(r) * h + g * 32, ws.input_d.data() + size_t(r) * (h / 32) + g);
    };
    // A few independent rows are cheaper than waking/joining a NUMA pool.
    // Expert GEMMs still use the configured full worker budget.
    if (m <= 8) for (int r = 0; r < m; ++r) quantize_row(r);
    else if (m > 1) {
        const auto& node = impl_->nodes[0];
        node.executor->pool->execute_per_thread(node.threads, [&](int tid) {
            for (int r = tid; r < m; r += node.threads) quantize_row(r);
        });
    }
    MoeStats stats;
    size_t a = 0;
    for (int e = 0; e < config().experts; ++e) if (!routes[e].empty()) {
        auto& active = ws.active[a++]; active.expert = e; active.routes = std::move(routes[e]);
        stats.routes += int(active.routes.size());
        for (const auto& node : impl_->nodes) {
            const auto& w = node.experts[e];
            for (const auto* p : {&w.gate, &w.up, &w.down})
                stats.streamed_weight_bytes += p->values.size() + p->scales.size();
        }
    }
    // Gather each expert's activations once, shared by all NUMA shards.
    if (active_count) {
        const auto& node = impl_->nodes[0];
        auto pack = [&](size_t index) {
            auto& active = ws.active[index];
            std::vector<int> rows; rows.reserve(active.routes.size());
            for (auto route : active.routes) rows.push_back(route.token);
            pack_quantized_rows(active.input, int(rows.size()), h, ws.input_q.data(), ws.input_d.data(), rows.data());
        };
        if (m <= 4) for (size_t j = 0; j < active_count; ++j) pack(j);
        else node.executor->pool->execute_per_thread(node.threads, [&](int tid) {
            for (size_t j = tid; j < active_count; j += node.threads) pack(j);
        });
    }
    ws.nodes.resize(impl_->nodes.size());
    std::vector<std::future<void>> futures;
    for (size_t i = 0; i < impl_->nodes.size(); ++i)
        futures.push_back(impl_->nodes[i].executor->launcher->submit([&, i] { impl_->run_node(i, m, weights, topk, ws); }));
    std::exception_ptr error;
    for (auto& f : futures) { try { f.get(); } catch (...) { if (!error) error = std::current_exception(); } }
    if (error) std::rethrow_exception(error);
    // Fixed node order gives deterministic accumulation without FP atomics.
    auto reduce = [&](size_t begin, size_t end) {
        for (size_t j = begin; j < end; j += 4) {
            auto sum = vdupq_n_f32(0);
            for (const auto& node : ws.nodes) sum = vaddq_f32(sum, vld1q_f32(node.output.data() + j));
            vst1q_f32(out + j, sum);
        }
    };
    const size_t elements = size_t(m) * h;
    if (elements < 256 * 1024) reduce(0, elements);
    else {
        futures.clear();
        const size_t cache_lines = elements / 16;
        for (size_t i = 0; i < impl_->nodes.size(); ++i) {
            const auto* node = &impl_->nodes[i];
            const size_t begin = cache_lines * i / impl_->nodes.size();
            const size_t end = cache_lines * (i + 1) / impl_->nodes.size();
            futures.push_back(node->executor->launcher->submit([&, node, begin, end] {
                node->executor->pool->execute_per_thread(node->threads, [&](int tid) {
                    reduce((begin + (end - begin) * tid / node->threads) * 16,
                           (begin + (end - begin) * (tid + 1) / node->threads) * 16);
                });
            }));
        }
        for (auto& future : futures) future.get();
    }
    stats.nodes = int(impl_->nodes.size()); stats.active_experts = int(active_count);
    for (const auto& node : impl_->nodes) stats.active_threads += node.threads;
    stats.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return stats;
}

std::vector<int64_t> MoE::packed_layout() const {
    std::vector<int64_t> result;
    int64_t offset = 0;
    const int64_t h = config().hidden, inter = config().intermediate;
    for (const auto& node : impl_->nodes) {
        for (int projection = 0; projection < 3; ++projection) {
            const int64_t n = projection < 2 ? node.width : h;
            const int64_t k = projection < 2 ? h : node.width;
            const int64_t values = ((n + 7) / 8) * (k / 32) * 128;
            const int64_t scales = ((n + 7) / 8) * (k / 32) * 8;
            const int64_t base = projection < 2 ? (projection * inter + node.offset) * h : node.offset;
            result.insert(result.end(), {n, k, offset, offset + values, projection < 2 ? 0 : 1,
                                          base, projection < 2 ? h : inter});
            offset += values + scales;
        }
    }
    return result;
}

void MoE::copy_expert_packed(int expert, uint8_t* output, size_t bytes) const {
    export_expert(expert, output, bytes, false);
}

void MoE::copy_expert_packed_npu(int expert, uint8_t* output, size_t bytes) const {
    export_expert(expert, output, bytes, true);
}

void MoE::export_expert(int expert, uint8_t* output, size_t bytes, bool npu_layout) const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (expert < 0 || expert >= config().experts || output == nullptr)
        throw std::invalid_argument("invalid MXFP4 packed expert destination/id");
    const auto layout = packed_layout();
    const size_t last = layout.size() - 7;
    const size_t required = size_t(layout[last + 3] + ((layout[last] + 7) / 8) * (layout[last + 1] / 32) * 8);
    if (bytes != required) throw std::invalid_argument("MXFP4 packed destination size mismatch");
    for (const auto& node : impl_->nodes)
        if (!node.experts[expert].loaded) throw std::invalid_argument("MXFP4 expert not loaded");
    std::vector<std::future<void>> futures;
    futures.reserve(impl_->nodes.size());
    std::exception_ptr error;
    try {
        for (size_t index = 0; index < impl_->nodes.size(); ++index) {
            const auto* node = &impl_->nodes[index];
            futures.push_back(node->executor->launcher->submit([&, node, index] {
                const auto& weight = node->experts[expert];
                const PackedWeights* projections[] = {&weight.gate, &weight.up, &weight.down};
                node->executor->pool->execute_per_thread(node->threads, [&](int tid) {
                    for (int p = 0; p < 3; ++p) {
                        const auto& packed = *projections[p];
                        if (npu_layout) {
                            // Align panel ranges so scale writes never false-share
                            // 64-byte lines, including down K=576 NUMA shards.
                            const size_t alignment = 8 / std::gcd(packed.k / 32, 8);
                            const size_t panels = (size_t(packed.n) + 7) / 8;
                            const size_t chunks = (panels + alignment - 1) / alignment;
                            const size_t begin = std::min(panels, chunks * tid / node->threads * alignment);
                            const size_t end = std::min(panels, chunks * (tid + 1) / node->threads * alignment);
                            repack_npu_panels(packed, output + layout[(index*3+p)*7+2],
                                             output + layout[(index*3+p)*7+3], begin, end);
                            continue;
                        }
                        auto copy = [&](const auto& source, int field) {
                            const size_t lines = (source.size() + 63) / 64;
                            const size_t begin = std::min(source.size(), lines * tid / node->threads * 64);
                            const size_t end = std::min(source.size(), lines * (tid + 1) / node->threads * 64);
                            if (end > begin) std::memcpy(output + layout[(index * 3 + p) * 7 + field] + begin,
                                                       source.data() + begin, end - begin);
                        };
                        copy(packed.values, 2); copy(packed.scales, 3);
                    }
                });
            }));
        }
    } catch (...) {
        error = std::current_exception();
    }
    for (auto& future : futures) {
        try {
            future.get();
        } catch (...) {
            if (!error) error = std::current_exception();
        }
    }
    if (error) std::rethrow_exception(error);
}

size_t MoE::packed_bytes() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    size_t result = 0;
    for (const auto& node : impl_->nodes) for (const auto& e : node.experts)
        for (const auto* p : {&e.gate, &e.up, &e.down}) result += p->values.size() + p->scales.size();
    return result;
}
}  // namespace mxfp4
