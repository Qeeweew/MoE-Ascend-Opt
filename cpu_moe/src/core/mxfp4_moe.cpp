#include "mxfp4_moe.h"
#include "mxfp4_gemm.h"
#include "moe_numa.h"
#include "moe_routes.h"
#include "swiglu_neon.h"

#include <arm_neon.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <sstream>

namespace mxfp4 {
namespace {
constexpr int column_tile = 64;
constexpr int row_tile = 32;

struct Expert { PackedWeights gate, up, down; bool loaded = false; };
struct Active {
    cpu_moe::ExpertRoutes routes;
    PackedActivations input;
    const int8_t* aq = nullptr;
    const float* ad = nullptr;
};
struct GateJob { int active, row, rows, column, columns; };
struct NodeWork {
    std::vector<PackedActivations> hidden;
    std::vector<float> output;
    std::vector<float> mid;
    std::vector<GateJob> jobs;
};
struct Workspace {
    cpu_moe::RoutePlan plan;
    std::vector<uint8_t> token_seen;
    std::vector<int> active_tokens;
    std::vector<size_t> multi_row_active;
    std::vector<int8_t> input_q;
    std::vector<float> input_d;
    std::vector<Active> active;
    std::vector<NodeWork> nodes;
};
thread_local Workspace workspace;

void activate_quantize(const float* gate, const float* up, int rows, int cols,
                       int row_begin, int column_begin, float limit, bool bf16,
                       PackedActivations& hidden) {
    alignas(16) float values[32];
    alignas(16) int8_t q[32];
    for (int r = 0; r < rows; ++r)
        for (int g = 0; g < cols; g += 32) {
            for (int j = 0; j < 32; j += 4) {
                auto a = vld1q_f32(gate + size_t(r) * cols + g + j);
                auto b = vld1q_f32(up + size_t(r) * cols + g + j);
                if (bf16) { a = cpu_moe::bf16_round(a); b = cpu_moe::bf16_round(b); }
                auto result = cpu_moe::clipped_swiglu(a, b, limit);
                if (bf16) result = cpu_moe::bf16_round(result);
                vst1q_f32(values + j, result);
            }
            float d;
            quantize_block32(values, q, &d);
            store_activation_block(hidden, row_begin + r, (column_begin + g) / 32, q, d);
        }
}
}  // namespace

struct MoE::Impl {
    struct Node : cpu_moe::Shard {
        std::vector<Expert> experts;
    };
    MoeConfig config;
    int local_i;
    std::vector<Node> nodes;
    mutable std::mutex mutex;

    explicit Impl(MoeConfig c) : config(std::move(c)) {
        if (config.experts <= 0 || config.hidden <= 0 || config.hidden % 32 ||
            config.tp_size <= 0 || config.intermediate <= 0 || config.intermediate % 32 ||
            config.threads_per_node < 0 || !cpu_moe::finite_float(config.swiglu_limit))
            throw std::invalid_argument("invalid MXFP4 MoE dimensions/TP: each intermediate shard must align to 32");
        local_i = config.intermediate;
        for (auto& shard : cpu_moe::make_shards(config))
            nodes.push_back({std::move(shard), std::vector<Expert>(config.experts)});
    }

    void run_node(size_t index, int m, const float* weights, int topk, Workspace& ws,
                  float* out, std::atomic<int>& nodes_done, std::atomic<bool>& abort_flag) const {
        const auto& node = nodes[index];
        auto& work = ws.nodes[index];
        auto& pool = *node.executor->pool;
        const int threads = node.threads;
        const int h = config.hidden, inter = node.width;
        const size_t num_nodes = nodes.size();
        const size_t active_count = ws.active.size();
        if (num_nodes > 1) work.output.resize(size_t(m) * h);
        float* const node_out_ptr = (num_nodes == 1) ? out : work.output.data();
        work.hidden.resize(active_count);

        bool all_small = true;
        for (size_t a = 0; a < active_count; ++a) {
            const int count = int(ws.active[a].routes.count);
            resize_activations(work.hidden[a], count, inter);
            if (count > 4) all_small = false;
        }

        const size_t groups_per_expert = size_t(inter) / 32;
        const size_t total_32_jobs = active_count * groups_per_expert;
        // Split small-batch decode/verify gate+up into 16-col (64B cache-line aligned) panels
        // whenever 32-col granularity creates >0 tail imbalance across local workers.
        const bool fine_gate_panels = all_small && (inter % 16 == 0) &&
                                      total_32_jobs < size_t(threads) * 12 &&
                                      (total_32_jobs % size_t(threads) != 0);

        work.jobs.clear();
        if (fine_gate_panels) {
            work.mid.resize(ws.plan.tokens.size() * size_t(inter));
        } else {
            for (size_t a = 0; a < active_count; ++a) {
                const int count = int(ws.active[a].routes.count);
                const int columns_per_job = count <= 4 ? 32 : column_tile;
                for (int row = 0; row < count; row += row_tile)
                    for (int col = 0; col < inter; col += columns_per_job)
                        work.jobs.push_back({int(a), row, std::min(row_tile, count - row),
                                             col, std::min(columns_per_job, inter - col)});
            }
        }
        const bool unequal_tiles = !work.jobs.empty() && std::any_of(
            work.jobs.begin(), work.jobs.end(), [&](const GateJob& job) {
                return job.rows != work.jobs.front().rows || job.columns != work.jobs.front().columns;
            });
        std::atomic<size_t> next_job{0};
        const bool dynamic_gate = !fine_gate_panels && work.jobs.size() >= size_t(threads) * 4;
        const size_t gate_grain = unequal_tiles ? 1 : 2;
        const int down_tiles = (h + column_tile - 1) / column_tile;
        const size_t total_elems = size_t(m) * size_t(h);
        const size_t total_lines = total_elems / 16;  // h % 32 == 0 => exact 64B cache lines
        const size_t node_line_begin = total_lines * index / num_nodes;
        const size_t node_line_end = total_lines * (index + 1) / num_nodes;

        pool.execute_per_thread(threads, [&](int tid) {
            if (fine_gate_panels) {
                alignas(64) float gate[4 * 16], up[4 * 16];
                const size_t panels16 = size_t(inter) / 16;
                const size_t total_16_jobs = active_count * panels16;
                const size_t j_begin = total_16_jobs * size_t(tid) / size_t(threads);
                const size_t j_end = total_16_jobs * size_t(tid + 1) / size_t(threads);
                const bool bf16 = config.bf16_handoff;
                const float limit = config.swiglu_limit;
                for (size_t jb = j_begin; jb < j_end; ++jb) {
                    const size_t a = jb / panels16;
                    const int col = int(jb % panels16) * 16;
                    const auto& active = ws.active[a];
                    const int rows = int(active.routes.count);
                    const auto& expert = node.experts[active.routes.expert];
                    gemm_view(rows, 16, h, active.aq, active.ad, expert.gate, col, gate, 16);
                    gemm_view(rows, 16, h, active.aq, active.ad, expert.up, col, up, 16);
                    for (int r = 0; r < rows; ++r) {
                        float* dst = work.mid.data() + (active.routes.first + size_t(r)) * size_t(inter) + col;
                        for (int j = 0; j < 16; j += 4) {
                            auto ga = vld1q_f32(gate + r * 16 + j);
                            auto ub = vld1q_f32(up + r * 16 + j);
                            if (bf16) { ga = cpu_moe::bf16_round(ga); ub = cpu_moe::bf16_round(ub); }
                            auto res = cpu_moe::clipped_swiglu(ga, ub, limit);
                            if (bf16) res = cpu_moe::bf16_round(res);
                            vst1q_f32(dst + j, res);
                        }
                    }
                }
                pool.barrier();
                // Quantize 32-element intermediate blocks in parallel (each worker owns disjoint (a, g)).
                const size_t q_begin = total_32_jobs * size_t(tid) / size_t(threads);
                const size_t q_end = total_32_jobs * size_t(tid + 1) / size_t(threads);
                alignas(16) int8_t qq[32];
                for (size_t qb = q_begin; qb < q_end; ++qb) {
                    const size_t a = qb / groups_per_expert;
                    const int g = int(qb % groups_per_expert);
                    const auto& active = ws.active[a];
                    const int rows = int(active.routes.count);
                    auto& hid = work.hidden[a];
                    for (int r = 0; r < rows; ++r) {
                        const float* src = work.mid.data() + (active.routes.first + size_t(r)) * size_t(inter) + g * 32;
                        float d;
                        quantize_block32(src, qq, &d);
                        store_activation_block(hid, r, g, qq, d);
                    }
                }
                pool.barrier();
            } else {
                alignas(64) float gate[row_tile * column_tile], up[row_tile * column_tile];
                auto run_gate_job = [&](size_t job) {
                    const auto& task = work.jobs[job];
                    const auto& active = ws.active[task.active];
                    const auto& expert = node.experts[active.routes.expert];
                    const auto* aq = active.aq + size_t(task.row) * h;
                    const auto* ad = active.ad + size_t(task.row) * (h / 32);
                    gemm_view(task.rows, task.columns, h, aq, ad, expert.gate, task.column, gate, task.columns);
                    gemm_view(task.rows, task.columns, h, aq, ad, expert.up, task.column, up, task.columns);
                    activate_quantize(gate, up, task.rows, task.columns, task.row, task.column,
                                      config.swiglu_limit, config.bf16_handoff, work.hidden[task.active]);
                };
                if (dynamic_gate) {
                    const size_t njobs = work.jobs.size();
                    while (true) {
                        const size_t s = next_job.fetch_add(gate_grain, std::memory_order_relaxed);
                        if (s >= njobs) break;
                        const size_t e = std::min(njobs, s + gate_grain);
                        for (size_t job = s; job < e; ++job) run_gate_job(job);
                    }
                } else {
                    const size_t begin = unequal_tiles ? size_t(tid) : work.jobs.size() * size_t(tid) / size_t(threads);
                    const size_t end = unequal_tiles ? work.jobs.size() : work.jobs.size() * size_t(tid + 1) / size_t(threads);
                    const size_t step = unequal_tiles ? size_t(threads) : 1;
                    for (size_t job = begin; job < end; job += step) run_gate_job(job);
                }
                pool.barrier();
            }

            // Contiguous column ownership per worker; accumulate in L1 stack buffer for small-M.
            const int t_begin = down_tiles * tid / threads;
            const int t_end = down_tiles * (tid + 1) / threads;
            if (m <= 8) {
                alignas(64) float acc[8 * column_tile];
                alignas(64) float down[8 * column_tile];
                for (int tile = t_begin; tile < t_end; ++tile) {
                    const int col = tile * column_tile, cols = std::min(column_tile, h - col);
                    std::fill_n(acc, size_t(m) * size_t(cols), 0.f);
                    for (size_t a = 0; a < active_count; ++a) {
                        const auto& active = ws.active[a];
                        const auto& expert = node.experts[active.routes.expert];
                        const auto& hidden = work.hidden[a];
                        const int rows = hidden.m;
                        gemm_view(rows, cols, inter, hidden.values.data(), hidden.scales.data(),
                                  expert.down, col, down, cols);
                        for (int r = 0; r < rows; ++r) {
                            const size_t pos = active.routes.first + size_t(r);
                            const int token = ws.plan.tokens[pos];
                            float* dst = acc + size_t(token) * size_t(cols);
                            const float w = weights[size_t(token) * topk + ws.plan.slots[pos]];
                            const float* src = down + size_t(r) * size_t(cols);
                            for (int j = 0; j < cols; j += 4)
                                vst1q_f32(dst + j, vfmaq_n_f32(vld1q_f32(dst + j), vld1q_f32(src + j), w));
                        }
                    }
                    for (int r = 0; r < m; ++r)
                        std::memcpy(node_out_ptr + size_t(r) * size_t(h) + col,
                                    acc + size_t(r) * size_t(cols), size_t(cols) * sizeof(float));
                }
            } else {
                alignas(64) float down[row_tile * column_tile];
                for (int tile = t_begin; tile < t_end; ++tile) {
                    const int col = tile * column_tile, cols = std::min(column_tile, h - col);
                    for (int r = 0; r < m; ++r) std::fill_n(node_out_ptr + size_t(r) * h + col, cols, 0.f);
                    for (size_t a = 0; a < active_count; ++a) {
                        const auto& active = ws.active[a];
                        const auto& expert = node.experts[active.routes.expert];
                        const auto& hidden = work.hidden[a];
                        for (int row = 0; row < hidden.m; row += row_tile) {
                            const int rows = std::min(row_tile, hidden.m - row);
                            gemm_view(rows, cols, inter, hidden.values.data() + size_t(row) * inter,
                                       hidden.scales.data() + size_t(row) * (inter / 32), expert.down, col, down, cols);
                            for (int r = 0; r < rows; ++r) {
                                const size_t pos = active.routes.first + size_t(row + r);
                                const int token = ws.plan.tokens[pos];
                                float* dst = node_out_ptr + size_t(token) * h + col;
                                const float w = weights[size_t(token) * topk + ws.plan.slots[pos]];
                                for (int j = 0; j < cols; j += 4)
                                    vst1q_f32(dst + j, vfmaq_n_f32(vld1q_f32(dst + j), vld1q_f32(down + r * cols + j), w));
                            }
                        }
                    }
                }
            }

            // Fused parallel cross-NUMA reduction inside on_nodes (zero extra pool wakeup).
            if (num_nodes > 1) {
                pool.barrier();
                if (tid == 0) {
                    nodes_done.fetch_add(1, std::memory_order_acq_rel);
                    while (nodes_done.load(std::memory_order_acquire) < int(num_nodes) &&
                           !abort_flag.load(std::memory_order_acquire)) {
                        nanovllm::detail::cpu_pause();
                    }
                }
                pool.barrier();
                if (!abort_flag.load(std::memory_order_acquire)) {
                    const size_t span = node_line_end - node_line_begin;
                    const size_t begin = (node_line_begin + span * size_t(tid) / size_t(threads)) * 16;
                    const size_t end = (node_line_begin + span * size_t(tid + 1) / size_t(threads)) * 16;
                    for (size_t j = begin; j < end; j += 4) {
                        auto sum = vld1q_f32(ws.nodes[0].output.data() + j);
                        for (size_t n = 1; n < num_nodes; ++n)
                            sum = vaddq_f32(sum, vld1q_f32(ws.nodes[n].output.data() + j));
                        vst1q_f32(out + j, sum);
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
    std::vector<Expert> staged(impl_->nodes.size());
    cpu_moe::on_nodes(impl_->nodes, [&](size_t index, const Impl::Node& dest) {
        auto& packed = staged[index];
        const int h = config().hidden, threads = dest.threads;
        // Allocate on the shard launcher; worker writes first-touch pages.
        packed.gate = allocate_packed_weights(dest.width, h);
        packed.up = allocate_packed_weights(dest.width, h);
        packed.down = allocate_packed_weights(h, dest.width);
        std::vector<uint8_t> gate_safe(threads), up_safe(threads), down_safe(threads);
        std::vector<std::exception_ptr> errors(threads);
        dest.executor->pool->execute_per_thread(threads, [&](int tid) {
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
                gate_safe[tid] = pack(packed.gate, w1 + size_t(dest.offset) * (h / 2),
                                      s1 + size_t(dest.offset) * (h / 32), h / 2, h / 32);
                up_safe[tid] = pack(packed.up, w3 + size_t(dest.offset) * (h / 2),
                                    s3 + size_t(dest.offset) * (h / 32), h / 2, h / 32);
                down_safe[tid] = pack(packed.down, w2 + dest.offset / 2, s2 + dest.offset / 32,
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
    });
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
    ws.plan.build(m, topk, config().experts, ids, weights,
                  [&](int e) { return impl_->nodes.front().experts[e].loaded; });
    const size_t active_count = ws.plan.active.size();
    MoeStats stats;
    stats.nodes = int(impl_->nodes.size());
    stats.active_experts = int(active_count);
    for (const auto& node : impl_->nodes) stats.active_threads += node.threads;
    if (active_count == 0) {
        if (m) std::fill_n(out, size_t(m) * h, 0.f);
        stats.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        return stats;
    }

    ws.token_seen.assign(size_t(m), 0);
    ws.active_tokens.clear();
    for (int token : ws.plan.tokens) {
        if (!ws.token_seen[token]) {
            ws.token_seen[token] = 1;
            ws.active_tokens.push_back(token);
        }
    }

    ws.active.resize(active_count);
    ws.input_q.resize(size_t(m) * h);
    ws.input_d.resize(size_t(m) * (h / 32));
    auto quantize_row = [&](int64_t r) {
        for (int g = 0; g < h / 32; ++g)
            quantize_block32(x + size_t(r) * h + g * 32,
                             ws.input_q.data() + size_t(r) * h + g * 32,
                             ws.input_d.data() + size_t(r) * (h / 32) + g);
    };
    const size_t n_act_tok = ws.active_tokens.size();
    if (n_act_tok == 1 || impl_->nodes[0].threads <= 1) {
        for (size_t idx = 0; idx < n_act_tok; ++idx) quantize_row(ws.active_tokens[idx]);
    } else {
        const auto& node = impl_->nodes[0];
        const int workers = std::min<int>(int(n_act_tok), node.threads);
        node.executor->pool->execute_per_thread(workers, [&](int tid) {
            for (size_t idx = size_t(tid); idx < n_act_tok; idx += size_t(workers))
                quantize_row(ws.active_tokens[idx]);
        });
    }

    stats.routes = ws.plan.tokens.size();
    ws.multi_row_active.clear();
    for (size_t a = 0; a < active_count; ++a) {
        ws.active[a].routes = ws.plan.active[a];
        const int e = ws.plan.active[a].expert;
        for (const auto& node : impl_->nodes) {
            const auto& w = node.experts[e];
            for (const auto* p : {&w.gate, &w.up, &w.down})
                stats.streamed_weight_bytes += p->values.size() + p->scales.size();
        }
        if (ws.active[a].routes.count == 1) {
            // Single-row packed activation layout is byte-identical to contiguous row storage.
            const size_t tok = size_t(ws.plan.tokens[ws.active[a].routes.first]);
            ws.active[a].aq = ws.input_q.data() + tok * h;
            ws.active[a].ad = ws.input_d.data() + tok * (h / 32);
        } else {
            ws.multi_row_active.push_back(a);
        }
    }
    if (!ws.multi_row_active.empty()) {
        auto pack = [&](size_t idx) {
            const size_t a = ws.multi_row_active[idx];
            auto& active = ws.active[a];
            pack_quantized_rows(active.input, int(active.routes.count), h, ws.input_q.data(), ws.input_d.data(),
                                ws.plan.tokens.data() + active.routes.first);
            active.aq = active.input.values.data();
            active.ad = active.input.scales.data();
        };
        const size_t n_multi = ws.multi_row_active.size();
        if (n_multi == 1 || impl_->nodes[0].threads <= 1) {
            for (size_t j = 0; j < n_multi; ++j) pack(j);
        } else {
            const auto& node = impl_->nodes[0];
            const int workers = std::min<int>(int(n_multi), node.threads);
            node.executor->pool->execute_per_thread(workers, [&](int tid) {
                for (size_t j = size_t(tid); j < n_multi; j += size_t(workers)) pack(j);
            });
        }
    }

    ws.nodes.resize(impl_->nodes.size());
    std::atomic<int> nodes_done{0};
    std::atomic<bool> abort_flag{false};
    cpu_moe::on_nodes(impl_->nodes, [&](size_t i, const Impl::Node&) {
        try {
            impl_->run_node(i, m, weights, topk, ws, out, nodes_done, abort_flag);
        } catch (...) {
            abort_flag.store(true, std::memory_order_release);
            throw;
        }
    });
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

std::vector<int64_t> MoE::grouped_packed_layout() const {
    const int64_t h = config().hidden, inter = config().intermediate;
    if (h <= 0 || h % 64 != 0 || inter <= 0 || inter % 64 != 0)
        throw std::invalid_argument("MXFP4 grouped NPU layout requires H%64==0 and I%64==0");
    const int64_t prod = h * inter;
    return {prod, prod / 16, prod / 2, prod / 32};
}

void MoE::copy_expert_packed_grouped_npu(int expert, uint8_t* output, size_t bytes) const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (expert < 0 || expert >= config().experts || output == nullptr)
        throw std::invalid_argument("invalid MXFP4 grouped packed expert destination/id");
    const auto segs = grouped_packed_layout();
    const size_t required = size_t(segs[0] + segs[1] + segs[2] + segs[3]);
    if (bytes != required)
        throw std::invalid_argument("MXFP4 grouped packed destination size mismatch");
    for (const auto& node : impl_->nodes) {
        if (!node.experts[expert].loaded)
            throw std::invalid_argument("MXFP4 expert not loaded");
        if (node.width % 16 != 0 || node.offset % 32 != 0 || node.width % 32 != 0)
            throw std::invalid_argument("MXFP4 grouped NPU export requires 32-aligned NUMA intermediate shards");
    }
    const size_t h = size_t(config().hidden), inter = size_t(config().intermediate);
    uint8_t* w13_p = output;
    uint8_t* w13_s = w13_p + segs[0];
    uint8_t* w2_p = w13_s + segs[1];
    uint8_t* w2_s = w2_p + segs[2];
    cpu_moe::on_nodes(impl_->nodes, [&](size_t, const Impl::Node& node) {
        const auto& weight = node.experts[expert];
        const size_t gu_tiles = size_t(node.width) / 16;
        const size_t dn_tiles = h / 16;
        const size_t gate_tile_off = size_t(node.offset) / 16;
        const size_t up_tile_off = (inter + size_t(node.offset)) / 16;
        node.executor->pool->execute_per_thread(node.threads, [&](int tid) {
            const size_t g_b = gu_tiles * tid / node.threads;
            const size_t g_e = gu_tiles * (tid + 1) / node.threads;
            repack_npu_grouped_tiles(
                weight.gate,
                w13_p + gate_tile_off * h * 8,
                w13_s + gate_tile_off * (h / 32) * 16,
                h, 0, g_b, g_e);
            repack_npu_grouped_tiles(
                weight.up,
                w13_p + up_tile_off * h * 8,
                w13_s + up_tile_off * (h / 32) * 16,
                h, 0, g_b, g_e);
            const size_t d_b = dn_tiles * tid / node.threads;
            const size_t d_e = dn_tiles * (tid + 1) / node.threads;
            repack_npu_grouped_tiles(
                weight.down,
                w2_p, w2_s,
                inter, size_t(node.offset), d_b, d_e);
        });
    });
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
    cpu_moe::on_nodes(impl_->nodes, [&](size_t index, const Impl::Node& node) {
        const auto& weight = node.experts[expert];
        const PackedWeights* projections[] = {&weight.gate, &weight.up, &weight.down};
        node.executor->pool->execute_per_thread(node.threads, [&](int tid) {
            for (int p = 0; p < 3; ++p) {
                const auto& packed = *projections[p];
                if (npu_layout) {
                    // Align panel ranges so scale writes never false-share
                    // 64-byte lines, including down K=576 NUMA shards.
                    const size_t alignment = 8 / std::gcd(packed.k / 32, 8);
                    const size_t panels = (size_t(packed.n) + 7) / 8;
                    const size_t chunks = (panels + alignment - 1) / alignment;
                    const size_t begin = std::min(panels, chunks * tid / node.threads * alignment);
                    const size_t end = std::min(panels, chunks * (tid + 1) / node.threads * alignment);
                    repack_npu_panels(packed, output + layout[(index*3+p)*7+2],
                                     output + layout[(index*3+p)*7+3], begin, end);
                    continue;
                }
                auto copy = [&](const auto& source, int field) {
                    const size_t lines = (source.size() + 63) / 64;
                    const size_t begin = std::min(source.size(), lines * tid / node.threads * 64);
                    const size_t end = std::min(source.size(), lines * (tid + 1) / node.threads * 64);
                    if (end > begin) std::memcpy(output + layout[(index * 3 + p) * 7 + field] + begin,
                                               source.data() + begin, end - begin);
                };
                copy(packed.values, 2); copy(packed.scales, 3);
            }
        });
    });
}

size_t MoE::packed_bytes() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    size_t result = 0;
    for (const auto& node : impl_->nodes) for (const auto& e : node.experts)
        for (const auto* p : {&e.gate, &e.up, &e.down}) result += p->values.size() + p->scales.size();
    return result;
}
}  // namespace mxfp4
