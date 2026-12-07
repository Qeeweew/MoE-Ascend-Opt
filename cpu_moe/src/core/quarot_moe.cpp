#include "quarot_export.h"
#include "quarot_moe.h"
#include "moe_numa.h"
#include "moe_routes.h"
#include "quarot_g32.h"
#include "swiglu_neon.h"

#include <chrono>
#include <optional>
#include <numeric>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize ("no-fast-math")
#endif

namespace quarot_g32 {
namespace {
constexpr int tile = 32;
struct Expert {
    Matrix gate, up, down;
    size_t bytes() const { return gate.bytes() + up.bytes() + down.bytes(); }
};
struct Block { int expert, count; size_t first; };
struct GateRange { size_t first, end; };
struct Workspace {
    std::vector<Block> blocks;
    std::vector<GateRange> gate_ranges;
    cpu_moe::RoutePlan plan;
    std::vector<uint8_t> token_seen;
    std::vector<int> active_tokens;
    std::vector<int8_t> input, hidden, packed;
    std::vector<float> input_scale, hidden_scale, rotated;
};
thread_local Workspace workspace;

}  // namespace

struct MoE::Impl {
    struct Node : cpu_moe::Shard {
        int down_begin, down_width;
        std::vector<std::optional<Expert>> experts;
    };
    cpu_moe::MoeConfig config;
    std::vector<Node> nodes;
    mutable std::mutex mutex;

    explicit Impl(cpu_moe::MoeConfig c) : config(std::move(c)) {
        // Each term is at most 127 * 8 * 16. Keep the full dot in signed INT32.
        const int max_depth = INT32_MAX / (127 * 128);
        if (config.experts <= 0 || config.tp_size <= 0 || config.threads_per_node < 0 ||
            config.hidden <= 0 || config.hidden % 64 || config.hidden > max_depth ||
            config.intermediate <= 0 || config.intermediate % 64 || config.intermediate > max_depth ||
            cpu_moe::nan_float(config.swiglu_limit) ||
            (config.gate_up_interleaved && config.intermediate % 256 != 0) ||
            (config.mid_hadamard != 32 && config.mid_hadamard != 128) ||
            (config.mid_hadamard == 128 && config.intermediate % 128 != 0))
            throw std::invalid_argument("invalid H32 G32 MoE dimensions, workers, layout, clip or mid_hadamard");
        auto shards = cpu_moe::make_shards(config);
        for (int j = 0; j < config.tp_size; ++j) {
            // Both GEMMs own output rows. Each channel unit has a single owner.
            const int tiles = config.hidden / tile;
            const int begin = int(int64_t(tiles) * j / config.tp_size) * tile;
            const int end = int(int64_t(tiles) * (j + 1) / config.tp_size) * tile;
            nodes.push_back({std::move(shards[j]), begin, end - begin,
                             std::vector<std::optional<Expert>>(config.experts)});
        }
    }

    template<class F>
    void on_rows(size_t count, size_t row_width, F&& work) const {
        if (count <= 1) {
            for (size_t r = 0; r < count; ++r) work(r);
            return;
        }
        // For small-batch decode/verify (e.g. M=2..4 inH32 or M=1..4 quantize_hidden),
        // parallelize on Node 0's local thread pool (zero cross-NUMA barrier) instead
        // of burning 22-93 us on a single core.
        if (count * row_width <= 65536) {
            const bool worth_local_pool =
                !nodes.empty() && nodes[0].threads > 1 &&
                (count >= 4 || (count >= 2 && row_width >= 2048));
            if (!worth_local_pool) {
                for (size_t r = 0; r < count; ++r) work(r);
                return;
            }
            const int active = std::min<int>(int(count), nodes[0].threads);
            nodes[0].executor->pool->execute_per_thread(active, [&](int tid) {
                for (size_t r = size_t(tid); r < count; r += size_t(active)) work(r);
            });
            return;
        }
        // The row callback uses only preallocated memory.
        cpu_moe::on_nodes(nodes, [&](size_t n, const Node& node) {
            size_t begin = count * n / nodes.size(), end = count * (n + 1) / nodes.size();
            node.executor->pool->execute_per_thread(node.threads, [&](int tid) {
                for (size_t r = begin + tid; r < end; r += node.threads) work(r);
            });
        });
    }
};

MoE::MoE(cpu_moe::MoeConfig config) : impl_(std::make_unique<Impl>(std::move(config))) {}
MoE::~MoE() = default;
const cpu_moe::MoeConfig& MoE::config() const { return impl_->config; }

void MoE::load_expert(int id, const uint8_t* w1, const uint8_t* s1,
                      const uint8_t* w3, const uint8_t* s3,
                      const uint8_t* w2, const uint8_t* s2) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (id < 0 || id >= config().experts || !w1 || !s1 || !w2 || !s2 || !w3 || !s3)
        throw std::invalid_argument("invalid G32 expert");
    std::vector<std::optional<Expert>> staged(impl_->nodes.size());
    cpu_moe::on_nodes(impl_->nodes, [&](size_t n, const Impl::Node& node) {
        const int h = config().hidden, i = config().intermediate;
        const bool interleaved = config().gate_up_interleaved;
        auto& expert = staged[n].emplace(Expert{Matrix(node.width, h), Matrix(node.width, h),
                                                Matrix(node.down_width, i)});
        std::vector<std::exception_ptr> errors(node.threads);
        node.executor->pool->execute_per_thread(node.threads, [&](int tid) {
            try {
                auto pack = [&](Matrix& matrix, int offset, bool permute,
                                const uint8_t* codes, const uint8_t* scales) {
                    int panels = matrix.rows / 8;
                    for (int p = panels * tid / node.threads; p < panels * (tid + 1) / node.threads; ++p)
                        pack_panel(matrix, p, offset + p * 8, permute, codes, scales);
                };
                pack(expert.gate, node.offset, interleaved, w1, s1);
                pack(expert.up, node.offset, interleaved, w3, s3);
                pack(expert.down, node.down_begin, false, w2, s2);
            } catch (...) { errors[tid] = std::current_exception(); }
        });
        for (const auto& error : errors) if (error) std::rethrow_exception(error);
    });
    for (size_t n = 0; n < staged.size(); ++n) impl_->nodes[n].experts[id] = std::move(staged[n]);
}

size_t MoE::packed_bytes() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    size_t bytes = 0;
    for (const auto& n : impl_->nodes)
        for (const auto& e : n.experts) if (e) bytes += e->bytes();
    return bytes;
}

std::vector<int64_t> MoE::packed_layout() const {
    const int64_t h = config().hidden, i = config().intermediate;
    return {i * h, i * h / 16, 2 * i * 4, h * i / 2, h * i / 32, h * 4};
}

void MoE::copy_expert_packed_npu(int e, uint8_t* out, size_t bytes) const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const int h = config().hidden, i = config().intermediate;
    const auto sizes = packed_layout();
    if (e < 0 || e >= config().experts || !impl_->nodes.front().experts[e] || !out ||
        bytes != size_t(std::accumulate(sizes.begin(), sizes.end(), int64_t(0))) ||
        h % 64 || i % 64)
        throw std::invalid_argument("invalid G32 NPU export expert, geometry or destination");

    CubeExport staging(h, i, out, config().gate_up_interleaved);
    for (const auto& node : impl_->nodes) {
        const auto& expert = *node.experts[e];
        staging.add_shard(expert.gate, expert.up, expert.down);
    }
    cpu_moe::on_nodes(impl_->nodes, [&](size_t index, const Impl::Node& node) {
        node.executor->pool->execute_per_thread(node.threads, [&](int tid) {
            staging.write(index, impl_->nodes.size(), tid, node.threads);
        });
    });
}

cpu_moe::MoeStats MoE::forward(int m, int topk, const float* x, const int32_t* ids,
                              const float* weights, float* output) const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const auto start = std::chrono::steady_clock::now();
    if (m < 0 || topk <= 0 || (m && (!x || !ids || !weights || !output)))
        throw std::invalid_argument("invalid G32 MoE input");
    const int h = config().hidden, i = config().intermediate;
    auto& ws = workspace;
    ws.plan.build(m, topk, config().experts, ids, weights,
                  [&](int e) { return impl_->nodes.front().experts[e].has_value(); });
    cpu_moe::MoeStats stats;
    stats.active_experts = ws.plan.active.size();
    stats.nodes = impl_->nodes.size();
    for (const auto& n : impl_->nodes) stats.active_threads += n.threads;
    if (ws.plan.active.empty()) {
        if (m) std::fill_n(output, size_t(m) * h, 0.f);
        stats.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        return stats;
    }

    auto& blocks = ws.blocks;
    auto& gate_ranges = ws.gate_ranges;
    blocks.clear();
    gate_ranges.clear();
    bool has_packed_rows = false;
    for (const auto& group : ws.plan.active) {
        const size_t first_block = blocks.size();
        for (size_t r = 0; r < group.count;) {
            const size_t remaining = group.count - r;
            int count = remaining >= 16 ? 16 : remaining >= 8 ? 8 : int(std::min<size_t>(4, remaining));
            blocks.push_back({group.expert, count, group.first + r});
            has_packed_rows |= count >= 8;
            r += count;
        }
        // Keep each pair of 32-channel gate/up panels in the worker L2
        // while advancing over row blocks of the same expert.
        constexpr size_t blocks_per_job = 8;
        for (size_t b = first_block; b < blocks.size(); b += blocks_per_job)
            gate_ranges.push_back({b, std::min(b + blocks_per_job, blocks.size())});
        for (const auto& n : impl_->nodes) stats.streamed_weight_bytes += n.experts[group.expert]->bytes();
    }

    ws.token_seen.assign(m, 0);
    ws.active_tokens.clear();
    for (int token : ws.plan.tokens) {
        if (!ws.token_seen[token]) {
            ws.token_seen[token] = 1;
            ws.active_tokens.push_back(token);
        }
    }

    ws.input.resize(size_t(m) * h);
    ws.input_scale.resize(m);
    ws.hidden.resize(ws.plan.tokens.size() * i);
    ws.hidden_scale.resize(ws.plan.tokens.size());
    ws.rotated.resize(std::max(ws.active_tokens.size() * h, ws.plan.tokens.size() * i));
    impl_->on_rows(ws.active_tokens.size(), size_t(h), [&](size_t idx) {
        const size_t r = ws.active_tokens[idx];
        float* rotated = ws.rotated.data() + idx * h;
        for (int j = 0; j < h; j += 32) hadamard32(x + r * h + j, rotated + j);
        ws.input_scale[r] = quantize_row(rotated, h, ws.input.data() + r * h);
    });

    if (has_packed_rows) {
        ws.packed.resize(ws.plan.tokens.size() * std::max(i, h));
        impl_->on_rows(blocks.size(), size_t(h) * 8, [&](size_t j) {
            const auto& block = blocks[j];
            if (block.count < 8) return;
            const int8_t* rows[16];
            for (int r = 0; r < block.count; ++r)
                rows[r] = ws.input.data() + size_t(ws.plan.tokens[block.first + r]) * h;
            pack_rows(h, block.count, rows, ws.packed.data() + block.first * h);
        });
    }

    const float limit = (cpu_moe::finite_float(config().swiglu_limit) && config().swiglu_limit > 0.f)
                            ? config().swiglu_limit
                            : 0.f;

    // For small-M decode/verify with few miss experts (e.g. Qwen3.8 I=640 -> node.width=160 -> 5 tiles/expert),
    // split gate/up into 16-row (64-byte cache-line aligned, zero false sharing) or 8-row panels with
    // contiguous per-thread assignment, deferring the fast in-place H32 butterfly to parallel quantize_hidden (bit-exact!).
    // Once there are >= 2*active_threads 32-row tiles (e.g. M=4 verify), use the 32-row fused H32 path directly.
    const size_t total_32_jobs = blocks.size() * size_t(i / tile);
    const bool fine_gate_panels = !has_packed_rows && (total_32_jobs < size_t(stats.active_threads) * 2);

    if (fine_gate_panels) {
        cpu_moe::on_nodes(impl_->nodes, [&](size_t, const Impl::Node& node) {
            // Prefer 16-row (64B cache-line aligned) panels when enough jobs exist to balance all threads.
            const bool use16 = (node.width % 16 == 0) &&
                               (blocks.size() * size_t(node.width / 16) >= size_t(node.threads) * 2);
            const int p_width = use16 ? 16 : 8;
            const int n_panels = node.width / p_width;
            const size_t total_jobs = blocks.size() * size_t(n_panels);
            node.executor->pool->execute_per_thread(node.threads, [&](int tid) {
                alignas(64) float gate[4 * 16], up[4 * 16];
                const size_t job_begin = total_jobs * size_t(tid) / size_t(node.threads);
                const size_t job_end = total_jobs * size_t(tid + 1) / size_t(node.threads);
                for (size_t job = job_begin; job < job_end; ++job) {
                    const auto& block = blocks[job / size_t(n_panels)];
                    const auto& expert = *node.experts[block.expert];
                    const int col = int(job % size_t(n_panels)) * p_width;
                    const int8_t* inputs[4];
                    float scales[4];
                    for (int r = 0; r < block.count; ++r) {
                        int token = ws.plan.tokens[block.first + r];
                        inputs[r] = ws.input.data() + size_t(token) * h;
                        scales[r] = ws.input_scale[token];
                    }
                    project(expert.gate, col, p_width, block.count, inputs, scales, gate, p_width);
                    project(expert.up, col, p_width, block.count, inputs, scales, up, p_width);
                    for (int r = 0; r < block.count; ++r) {
                        auto* dst = ws.rotated.data() + (block.first + r) * i + node.offset + col;
                        for (int j = 0; j < p_width; j += 4) {
                            auto a = cpu_moe::bf16_round(vld1q_f32(gate + r * p_width + j));
                            auto b = cpu_moe::bf16_round(vld1q_f32(up + r * p_width + j));
                            vst1q_f32(dst + j, cpu_moe::bf16_round(cpu_moe::clipped_swiglu(a, b, limit)));
                        }
                    }
                }
            });
        });
    } else {
        cpu_moe::on_nodes(impl_->nodes, [&](size_t, const Impl::Node& node) {
            const int tiles = node.width / tile;
            node.executor->pool->execute_per_thread(node.threads, [&](int tid) {
                alignas(64) float gate[16 * tile], up[16 * tile];
                for (size_t job = tid; job < gate_ranges.size() * tiles; job += node.threads) {
                    const auto range = gate_ranges[job / tiles];
                    const auto& expert = *node.experts[blocks[range.first].expert];
                    const int col = (job % tiles) * tile;
                    for (size_t b = range.first; b < range.end; ++b) {
                        const auto& block = blocks[b];
                        const int8_t* inputs[16];
                        float scales[16];
                        for (int r = 0; r < block.count; ++r) {
                            int token = ws.plan.tokens[block.first + r];
                            inputs[r] = ws.input.data() + size_t(token) * h;
                            scales[r] = ws.input_scale[token];
                        }
                        if (block.count >= 8) {
                            const auto* packed = ws.packed.data() + block.first * h;
                            project_packed(expert.gate, col, tile, block.count, packed, scales, gate, tile);
                            project_packed(expert.up, col, tile, block.count, packed, scales, up, tile);
                        } else {
                            project(expert.gate, col, tile, block.count, inputs, scales, gate, tile);
                            project(expert.up, col, tile, block.count, inputs, scales, up, tile);
                        }
                        for (int r = 0; r < block.count; ++r) {
                            auto* row = gate + r * tile;
                            for (int j = 0; j < tile; j += 4) {
                                auto a = cpu_moe::bf16_round(vld1q_f32(row + j));
                                auto b = cpu_moe::bf16_round(vld1q_f32(up + r * tile + j));
                                vst1q_f32(row + j, cpu_moe::bf16_round(cpu_moe::clipped_swiglu(a, b, limit)));
                            }
                            hadamard32(row, ws.rotated.data() + (block.first + r) * i + node.offset + col);
                        }
                    }
                }
            });
        });
    }
    // All intermediate channels must contribute to the same route absmax.
    const int mid_hadamard = config().mid_hadamard;
    auto quantize_hidden = [&](size_t route) {
        float* rot = ws.rotated.data() + route * i;
        if (fine_gate_panels) {
            for (int j = 0; j < i; j += 32) hadamard32(rot + j, rot + j);
        }
        if (mid_hadamard == 128) {
            hadamard128_outer(rot, i);
        }
        auto* row = ws.hidden.data() + route * i;
        ws.hidden_scale[route] = quantize_row(rot, i, row);
        return row;
    };
    if (has_packed_rows) {
        impl_->on_rows(blocks.size(), size_t(i) * 8, [&](size_t j) {
            const auto& block = blocks[j];
            const int8_t* rows[16];
            for (int r = 0; r < block.count; ++r) rows[r] = quantize_hidden(block.first + r);
            if (block.count >= 8) pack_rows(i, block.count, rows, ws.packed.data() + block.first * i);
        });
    } else {
        impl_->on_rows(ws.plan.tokens.size(), size_t(i), quantize_hidden);
    }
    cpu_moe::on_nodes(impl_->nodes, [&](size_t, const Impl::Node& node) {
        // Contiguous 8-row panel partitioning eliminates the 2.0x strided-tile imbalance
        // on Qwen4-35B (down_width=1024/512 across 20 threads) and keeps memory access
        // strictly sequential. For small-M decode/verify, accumulate into an L1 stack
        // buffer across all active experts and store to remote-NUMA `output` ONCE.
        const int panels8 = node.down_width / 8;
        node.executor->pool->execute_per_thread(node.threads, [&](int tid) {
            const int p_begin = panels8 * tid / node.threads;
            const int p_end = panels8 * (tid + 1) / node.threads;
            const int col_begin = p_begin * 8;
            const int my_cols = (p_end - p_begin) * 8;
            if (my_cols <= 0) return;

            if (!has_packed_rows && m <= 4 && my_cols <= 64) {
                alignas(64) float acc[4 * 64];
                alignas(64) float down[4 * 64];
                for (int r = 0; r < m; ++r) std::fill_n(acc + r * my_cols, my_cols, 0.f);
                for (const auto& block : blocks) {
                    const auto& matrix = node.experts[block.expert]->down;
                    const float* scales = ws.hidden_scale.data() + block.first;
                    const int8_t* inputs[4];
                    for (int r = 0; r < block.count; ++r)
                        inputs[r] = ws.hidden.data() + (block.first + r) * i;
                    project(matrix, col_begin, my_cols, block.count, inputs, scales, down, my_cols);
                    for (int r = 0; r < block.count; ++r) {
                        const size_t pos = block.first + r;
                        const int token = ws.plan.tokens[pos];
                        const float w = weights[size_t(token) * topk + ws.plan.slots[pos]];
                        float* dst = acc + token * my_cols;
                        const float* src = down + r * my_cols;
                        for (int j = 0; j < my_cols; j += 4) {
                            auto value = cpu_moe::bf16_round(vld1q_f32(src + j));
                            vst1q_f32(dst + j, vfmaq_n_f32(vld1q_f32(dst + j), value, w));
                        }
                    }
                }
                const int dest = node.down_begin + col_begin;
                for (int r = 0; r < m; ++r) {
                    std::memcpy(output + size_t(r) * h + dest, acc + r * my_cols, size_t(my_cols) * sizeof(float));
                }
                return;
            }

            alignas(64) float down[16 * tile];
            for (int off = 0; off < my_cols; off += tile) {
                const int chunk = std::min(tile, my_cols - off);
                const int col = col_begin + off;
                const int dest = node.down_begin + col;
                for (int r = 0; r < m; ++r) std::fill_n(output + size_t(r) * h + dest, chunk, 0.f);
                for (const auto& block : blocks) {
                    const auto& matrix = node.experts[block.expert]->down;
                    const float* scales = ws.hidden_scale.data() + block.first;
                    if (block.count >= 8) {
                        project_packed(matrix, col, chunk, block.count, ws.packed.data() + block.first * i, scales, down, chunk);
                    } else {
                        const int8_t* inputs[4];
                        for (int r = 0; r < block.count; ++r)
                            inputs[r] = ws.hidden.data() + (block.first + r) * i;
                        project(matrix, col, chunk, block.count, inputs, scales, down, chunk);
                    }
                    for (int r = 0; r < block.count; ++r) {
                        const size_t pos = block.first + r;
                        const int token = ws.plan.tokens[pos];
                        float w = weights[size_t(token) * topk + ws.plan.slots[pos]];
                        auto* out = output + size_t(token) * h + dest;
                        for (int j = 0; j < chunk; j += 4) {
                            auto value = cpu_moe::bf16_round(vld1q_f32(down + r * chunk + j));
                            vst1q_f32(out + j, vfmaq_n_f32(vld1q_f32(out + j), value, w));
                        }
                    }
                }
            }
        });
    });
    stats.routes = ws.plan.tokens.size();
    stats.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return stats;
}
}  // namespace quarot_g32
