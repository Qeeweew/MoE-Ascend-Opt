// Typed Torch dispatcher boundary for directly linked Ascend C launchers.
#include "common.h"
#include "launch.h"
#include <array>
#include <cstring>

namespace dsv41 {
namespace {
uint8_t *ptr(const at::Tensor &tensor) {
    return static_cast<uint8_t *>(tensor.data_ptr());
}
uint8_t *ptr(const std::optional<at::Tensor> &tensor) {
    return tensor ? ptr(*tensor) : nullptr;
}
void track(const at::Tensor &tensor, const c10_npu::NPUStream &stream) {
    TORCH_CHECK(tensor.device() == stream.device(), "native tensors must share one NPU");
    record(tensor, stream);
}
void track(const std::optional<at::Tensor> &tensor, const c10_npu::NPUStream &stream) {
    if (tensor)
        track(*tensor, stream);
}
uint32_t u32(int64_t value) {
    TORCH_CHECK(value >= 0 && value <= UINT32_MAX, "native scalar exceeds UINT32");
    return static_cast<uint32_t>(value);
}
float f32(double value) {
    // Preserve each operator's IEEE scalar contract (DSpark epsilon includes
    // nonfinite boundary tests); semantic validation belongs to its interface.
    return static_cast<float>(value);
}

uint8_t *mapped(const at::Tensor &tensor) {
    if (!tensor.device().is_cpu())
        return ptr(tensor);
    void *address = nullptr;
    acl_check(aclrtHostGetDevicePointer(tensor.data_ptr(), &address, 0),
              "aclrtHostGetDevicePointer");
    return static_cast<uint8_t *>(address);
}
#ifdef DSV41_CED
void ced_metadata(const at::Tensor &cu, const at::Tensor &row_map, const at::Tensor &requests,
                  const at::Tensor &tail_cu, const at::Tensor &live, int64_t batch, int64_t window,
                  int64_t capacity) {
    c10_npu::NPUGuard guard(cu.device());
    auto stream = c10_npu::getCurrentNPUStream(cu.get_device());
    track(cu, stream);
    track(row_map, stream);
    track(requests, stream);
    track(tail_cu, stream);
    track(live, stream);
    dsv41_ced_metadata_launch(stream.stream(), ptr(cu), ptr(row_map), ptr(requests), ptr(tail_cu),
                              ptr(live), u32(batch), u32(window), capacity);
}
#endif
#ifdef DSV41_CED
void ced_copy(int64_t blocks, const at::Tensor &source, const at::Tensor &row_map,
              const at::Tensor &output, int64_t map_rows, int64_t source_rows, int64_t output_rows,
              int64_t row_bytes, int64_t row_group, int64_t scatter, int64_t fill_byte) {
    c10_npu::NPUGuard guard(source.device());
    auto stream = c10_npu::getCurrentNPUStream(source.get_device());
    track(source, stream);
    track(row_map, stream);
    track(output, stream);
    dsv41_ced_copy_launch(stream.stream(), u32(blocks), ptr(source), ptr(row_map), ptr(output),
                          map_rows, source_rows, output_rows, row_bytes, u32(row_group),
                          u32(scatter), u32(fill_byte));
}
#endif
#ifdef DSV41_COMPRESSOR
void compressor_prepare(int64_t blocks, const at::Tensor &kv,
                        const std::optional<at::Tensor> &scores, const at::Tensor &gamma,
                        const at::Tensor &cu, const at::Tensor &requests, const at::Tensor &pending,
                        const at::Tensor &lengths, const at::Tensor &pooled,
                        const at::Tensor &latent, const at::Tensor &positions,
                        const at::Tensor &rope_positions, const at::Tensor &starts, int64_t tokens,
                        int64_t batches, int64_t slots, int64_t ratio) {
    c10_npu::NPUGuard guard(kv.device());
    auto stream = c10_npu::getCurrentNPUStream(kv.get_device());
    track(kv, stream);
    track(scores, stream);
    track(gamma, stream);
    track(cu, stream);
    track(requests, stream);
    track(pending, stream);
    track(lengths, stream);
    track(pooled, stream);
    track(latent, stream);
    track(positions, stream);
    track(rope_positions, stream);
    track(starts, stream);
    dsv41_compressor_prepare_launch(stream.stream(), u32(blocks), ptr(kv), ptr(scores), ptr(gamma),
                                    ptr(cu), ptr(requests), ptr(pending), ptr(lengths), ptr(pooled),
                                    ptr(latent), ptr(positions), ptr(rope_positions), ptr(starts),
                                    tokens, batches, slots, ratio);
}
#endif
#ifdef DSV41_COMPRESSOR
void compressor_commit(int64_t blocks, const at::Tensor &kv,
                       const std::optional<at::Tensor> &scores, const at::Tensor &cu,
                       const at::Tensor &requests, const at::Tensor &starts,
                       const at::Tensor &accepted, const at::Tensor &pending,
                       const at::Tensor &lengths, const at::Tensor &positions,
                       const at::Tensor &rope_positions, const at::Tensor &status, int64_t batches,
                       int64_t slots, int64_t ratio) {
    c10_npu::NPUGuard guard(kv.device());
    auto stream = c10_npu::getCurrentNPUStream(kv.get_device());
    track(kv, stream);
    track(scores, stream);
    track(cu, stream);
    track(requests, stream);
    track(starts, stream);
    track(accepted, stream);
    track(pending, stream);
    track(lengths, stream);
    track(positions, stream);
    track(rope_positions, stream);
    track(status, stream);
    dsv41_compressor_commit_launch(stream.stream(), u32(blocks), ptr(kv), ptr(scores), ptr(cu),
                                   ptr(requests), ptr(starts), ptr(accepted), ptr(pending),
                                   ptr(lengths), ptr(positions), ptr(rope_positions), ptr(status),
                                   batches, slots, ratio);
}
#endif
#ifdef DSV41_DSPARK_SCHEDULE
void dspark_schedule_prepare(int64_t blocks, const at::Tensor &confidence,
                             const at::Tensor &survival, int64_t rows, int64_t gamma,
                             int64_t columns, int64_t stride, double eps) {
    c10_npu::NPUGuard guard(confidence.device());
    auto stream = c10_npu::getCurrentNPUStream(confidence.get_device());
    track(confidence, stream);
    track(survival, stream);
    dsv41_dspark_schedule_prepare_launch(stream.stream(), u32(blocks), ptr(confidence),
                                         ptr(survival), rows, gamma, columns, stride, f32(eps));
}
#endif
#ifdef DSV41_DSPARK_SCHEDULE
void dspark_schedule_finish(int64_t blocks, const at::Tensor &survival, const at::Tensor &output,
                            int64_t rows, int64_t columns, int64_t stride, int64_t budget,
                            int64_t minimum, int64_t maximum) {
    c10_npu::NPUGuard guard(survival.device());
    auto stream = c10_npu::getCurrentNPUStream(survival.get_device());
    track(survival, stream);
    track(output, stream);
    dsv41_dspark_schedule_finish_launch(stream.stream(), u32(blocks), ptr(survival), ptr(output),
                                        rows, columns, stride, budget, minimum, maximum);
}
#endif
#ifdef DSV41_ENGRAM
void engram(int64_t blocks, const at::Tensor &codes, const at::Tensor &scales,
            const at::Tensor &ids, const at::Tensor &out, const at::Tensor &tables,
            const at::Tensor &groups, int64_t rows, int64_t vocab) {
    c10_npu::NPUGuard guard(ids.device());
    auto stream = c10_npu::getCurrentNPUStream(ids.get_device());
    track(ids, stream);
    track(out, stream);
    track(tables, stream);
    track(groups, stream);
    if (!codes.device().is_cpu())
        track(codes, stream);
    if (!scales.device().is_cpu())
        track(scales, stream);
    dsv41_engram_launch(stream.stream(), u32(blocks), mapped(codes), mapped(scales), ptr(ids),
                        ptr(out), ptr(tables), ptr(groups), rows, vocab);
}
#endif
#ifdef DSV41_ENGRAM_OPS
void engram_hash(int64_t blocks, const at::Tensor &ids, const at::Tensor &pos, const at::Tensor &cu,
                 const at::Tensor &slots, const at::Tensor &history, const at::Tensor &active,
                 const at::Tensor &map, const at::Tensor &mult, const at::Tensor &primes,
                 const at::Tensor &offsets, const at::Tensor &out, int64_t rows, int64_t batch,
                 int64_t history_rows, int64_t vocab, int64_t pad, int64_t image,
                 int64_t mm_shift) {
    c10_npu::NPUGuard guard(ids.device());
    auto stream = c10_npu::getCurrentNPUStream(ids.get_device());
    track(ids, stream);
    track(pos, stream);
    track(cu, stream);
    track(slots, stream);
    track(history, stream);
    track(active, stream);
    track(map, stream);
    track(mult, stream);
    track(primes, stream);
    track(offsets, stream);
    track(out, stream);
    dsv41_engram_hash_launch(stream.stream(), u32(blocks), ptr(ids), ptr(pos), ptr(cu), ptr(slots),
                             ptr(history), ptr(active), ptr(map), ptr(mult), ptr(primes),
                             ptr(offsets), ptr(out), rows, batch, history_rows, vocab, pad, image,
                             mm_shift);
}
#endif
#ifdef DSV41_ENGRAM_OPS
void engram_commit(int64_t blocks, const at::Tensor &ids, const at::Tensor &cu,
                   const at::Tensor &slots, const at::Tensor &accepted, const at::Tensor &history,
                   int64_t rows, int64_t batch, int64_t history_rows) {
    c10_npu::NPUGuard guard(ids.device());
    auto stream = c10_npu::getCurrentNPUStream(ids.get_device());
    track(ids, stream);
    track(cu, stream);
    track(slots, stream);
    track(accepted, stream);
    track(history, stream);
    dsv41_engram_commit_launch(stream.stream(), u32(blocks), ptr(ids), ptr(cu), ptr(slots),
                               ptr(accepted), ptr(history), rows, batch, history_rows);
}
#endif
#ifdef DSV41_ENGRAM_OPS
void engram_gate(int64_t blocks, const at::Tensor &hidden, const at::Tensor &kv,
                 const at::Tensor &qw, const at::Tensor &kw, const at::Tensor &active,
                 const at::Tensor &output, int64_t tokens, int64_t D, int64_t branches,
                 double inv_sqrt_hidden) {
    c10_npu::NPUGuard guard(hidden.device());
    auto stream = c10_npu::getCurrentNPUStream(hidden.get_device());
    track(hidden, stream);
    track(kv, stream);
    track(qw, stream);
    track(kw, stream);
    track(active, stream);
    track(output, stream);
    dsv41_engram_gate_launch(stream.stream(), u32(blocks), ptr(hidden), ptr(kv), ptr(qw), ptr(kw),
                             ptr(active), ptr(output), tokens, D, branches, f32(inv_sqrt_hidden));
}
#endif
#ifdef DSV41_FP8_WEIGHT
void fp8_weight(int64_t blocks, const at::Tensor &codes, const at::Tensor &scales,
                const at::Tensor &out, const at::Tensor &lut, const at::Tensor &groups,
                int64_t rows, int64_t cols) {
    c10_npu::NPUGuard guard(codes.device());
    auto stream = c10_npu::getCurrentNPUStream(codes.get_device());
    track(codes, stream);
    track(scales, stream);
    track(out, stream);
    track(lut, stream);
    track(groups, stream);
    dsv41_fp8_weight_launch(stream.stream(), u32(blocks), ptr(codes), ptr(scales), ptr(out),
                            ptr(lut), ptr(groups), rows, cols);
}
#endif
#ifdef DSV41_MHC
void mhc_reduce_stats(int64_t blocks, const at::Tensor &projection, const at::Tensor &squares,
                      const at::Tensor &scale, const at::Tensor &base, const at::Tensor &pre,
                      const at::Tensor &post, const at::Tensor &comb, int64_t rows,
                      int64_t padded_rows, int64_t splits, int64_t width, double rms_eps) {
    c10_npu::NPUGuard guard(projection.device());
    auto stream = c10_npu::getCurrentNPUStream(projection.get_device());
    track(projection, stream);
    track(squares, stream);
    track(scale, stream);
    track(base, stream);
    track(pre, stream);
    track(post, stream);
    track(comb, stream);
    dsv41_mhc_reduce_stats_launch(stream.stream(), u32(blocks), ptr(projection), ptr(squares),
                                  ptr(scale), ptr(base), ptr(pre), ptr(post), ptr(comb), rows,
                                  padded_rows, splits, width, f32(rms_eps));
}
#endif
#ifdef DSV41_MXFP4_PREFILL
void mxfp4_decode(int64_t blocks, const at::Tensor &packed, const at::Tensor &gateup,
                  const at::Tensor &down, const at::Tensor &metadata, int64_t segments) {
    c10_npu::NPUGuard guard(packed.device());
    auto stream = c10_npu::getCurrentNPUStream(packed.get_device());
    track(packed, stream);
    track(gateup, stream);
    track(down, stream);
    track(metadata, stream);
    dsv41_mxfp4_decode_launch(stream.stream(), u32(blocks), ptr(packed), ptr(gateup), ptr(down),
                              ptr(metadata), segments);
}
#endif
#ifdef DSV41_MXFP4_PREFILL
void mxfp4_gather(int64_t blocks, const at::Tensor &x, const at::Tensor &order,
                  const at::Tensor &out, int64_t first, int64_t rows, int64_t hidden,
                  int64_t topk) {
    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    track(x, stream);
    track(order, stream);
    track(out, stream);
    dsv41_mxfp4_gather_launch(stream.stream(), u32(blocks), ptr(x), ptr(order), ptr(out), first,
                              rows, hidden, topk);
}
#endif
#ifdef DSV41_MXFP4_PREFILL
void mxfp4_activate(int64_t blocks, const at::Tensor &gu, const at::Tensor &out, int64_t rows,
                    int64_t inter, double limit) {
    c10_npu::NPUGuard guard(gu.device());
    auto stream = c10_npu::getCurrentNPUStream(gu.get_device());
    track(gu, stream);
    track(out, stream);
    dsv41_mxfp4_activate_launch(stream.stream(), u32(blocks), ptr(gu), ptr(out), rows, inter,
                                f32(limit));
}
#endif
#ifdef DSV41_MXFP4_PREFILL
void mxfp4_scatter(int64_t blocks, const at::Tensor &x, const at::Tensor &order,
                   const at::Tensor &weights, const at::Tensor &out, int64_t first, int64_t rows,
                   int64_t hidden, int64_t topk) {
    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    track(x, stream);
    track(order, stream);
    track(weights, stream);
    track(out, stream);
    dsv41_mxfp4_scatter_launch(stream.stream(), u32(blocks), ptr(x), ptr(order), ptr(weights),
                               ptr(out), first, rows, hidden, topk);
}
#endif
#ifdef DSV41_POSITION_QUANT
void position_quant(int64_t blocks, const at::Tensor &x, const std::optional<at::Tensor> &cos,
                    const std::optional<at::Tensor> &sin, const at::Tensor &y,
                    const std::optional<at::Tensor> &scales, const at::Tensor &tables, int64_t rows,
                    int64_t heads, int64_t dim, int64_t mode, bool inverse) {
    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    track(x, stream);
    track(cos, stream);
    track(sin, stream);
    track(y, stream);
    track(scales, stream);
    track(tables, stream);
    dsv41_position_quant_launch(stream.stream(), u32(blocks), ptr(x), ptr(cos), ptr(sin), ptr(y),
                                ptr(scales), ptr(tables), rows, u32(heads), u32(dim), u32(mode),
                                inverse);
}
#endif
#ifdef DSV41_POSITION_QUANT
void cache_scatter(int64_t blocks, const at::Tensor &values,
                   const std::optional<at::Tensor> &scales, const at::Tensor &slots,
                   const at::Tensor &cache, const std::optional<at::Tensor> &cache_scales,
                   int64_t rows, int64_t capacity, int64_t dim, int64_t dtype) {
    c10_npu::NPUGuard guard(values.device());
    auto stream = c10_npu::getCurrentNPUStream(values.get_device());
    track(values, stream);
    track(scales, stream);
    track(slots, stream);
    track(cache, stream);
    track(cache_scales, stream);
    dsv41_cache_scatter_launch(stream.stream(), u32(blocks), ptr(values), ptr(scales), ptr(slots),
                               ptr(cache), ptr(cache_scales), rows, capacity, u32(dim), u32(dtype));
}
#endif
#ifdef DSV41_POSITION_QUANT
void rope_cache_gather(int64_t blocks, const at::Tensor &cos_cache, const at::Tensor &sin_cache,
                       const at::Tensor &positions, const std::optional<at::Tensor> &input_slots,
                       const at::Tensor &cos_out, const at::Tensor &sin_out,
                       const at::Tensor &valid_out, const std::optional<at::Tensor> &slots_out,
                       int64_t rows, int64_t cache_rows) {
    c10_npu::NPUGuard guard(cos_cache.device());
    auto stream = c10_npu::getCurrentNPUStream(cos_cache.get_device());
    track(cos_cache, stream);
    track(sin_cache, stream);
    track(positions, stream);
    track(input_slots, stream);
    track(cos_out, stream);
    track(sin_out, stream);
    track(valid_out, stream);
    track(slots_out, stream);
    dsv41_rope_cache_gather_launch(stream.stream(), u32(blocks), ptr(cos_cache), ptr(sin_cache),
                                   ptr(positions), ptr(input_slots), ptr(cos_out), ptr(sin_out),
                                   ptr(valid_out), ptr(slots_out), rows, cache_rows);
}
#endif
#ifdef DSV41_QLI
void qli(int64_t blocks, const std::vector<int64_t> &config, const at::Tensor &q,
         const at::Tensor &k, const at::Tensor &w, const at::Tensor &qs, const at::Tensor &ks,
         const at::Tensor &cu, const at::Tensor &lengths, const at::Tensor &residual,
         const at::Tensor &pages, const at::Tensor &metadata,
         const std::optional<at::Tensor> &candidates, const at::Tensor &indices,
         const std::optional<at::Tensor> &candidate_out, const at::Tensor &workspace) {
    c10_npu::NPUGuard guard(q.device());
    auto stream = c10_npu::getCurrentNPUStream(q.get_device());
    track(q, stream);
    track(k, stream);
    track(w, stream);
    track(qs, stream);
    track(ks, stream);
    track(cu, stream);
    track(lengths, stream);
    track(residual, stream);
    track(pages, stream);
    track(metadata, stream);
    track(candidates, stream);
    track(indices, stream);
    track(candidate_out, stream);
    track(workspace, stream);
    TORCH_CHECK(config.size() == 19, "invalid QLI tiling");
    std::array<uint32_t, 19> values;
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = u32(config[i]);
    optiling::detail::QLIV2TilingData tiling;
    memcpy(&tiling, values.data(), sizeof(tiling));
    dsv41_qli_launch(stream.stream(), u32(blocks), &tiling, ptr(q), ptr(k), ptr(w), ptr(qs),
                     ptr(ks), ptr(cu), ptr(lengths), ptr(residual), ptr(pages), ptr(metadata),
                     ptr(candidates), ptr(indices), ptr(candidate_out), ptr(workspace));
}
#endif
#ifdef DSV41_ROUTER
void router(int64_t b, const at::Tensor &x, const std::optional<at::Tensor> &bias,
            const at::Tensor &ids, const at::Tensor &w, const std::optional<at::Tensor> &live,
            int64_t m, int64_t e, double factor) {
    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    track(x, stream);
    track(bias, stream);
    track(ids, stream);
    track(w, stream);
    track(live, stream);
    dsv41_router_launch(stream.stream(), u32(b), ptr(x), ptr(bias), ptr(ids), ptr(w), ptr(live), m,
                        u32(e), f32(factor));
}
#endif
#ifdef DSV41_ROUTER
void router_vl(int64_t b, const at::Tensor &x, const std::optional<at::Tensor> &bias,
               const at::Tensor &ids, const at::Tensor &w, const std::optional<at::Tensor> &live,
               int64_t m, int64_t e, double factor, const at::Tensor &alt,
               const at::Tensor &images) {
    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    track(x, stream);
    track(bias, stream);
    track(ids, stream);
    track(w, stream);
    track(live, stream);
    track(alt, stream);
    track(images, stream);
    dsv41_router_vl_launch(stream.stream(), u32(b), ptr(x), ptr(bias), ptr(ids), ptr(w), ptr(live),
                           m, u32(e), f32(factor), ptr(alt), ptr(images));
}
#endif
#ifdef DSV41_ROUTER
void router_plan(int64_t b, const at::Tensor &x, const std::optional<at::Tensor> &bias,
                 const at::Tensor &ids, const at::Tensor &w, const std::optional<at::Tensor> &live,
                 int64_t m, int64_t e, double factor, const std::optional<at::Tensor> &alt,
                 const std::optional<at::Tensor> &images, const at::Tensor &hist,
                 const at::Tensor &ranks, const at::Tensor &fragments, const at::Tensor &counts,
                 const at::Tensor &offsets, const at::Tensor &order) {
    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    track(x, stream);
    track(bias, stream);
    track(ids, stream);
    track(w, stream);
    track(live, stream);
    track(alt, stream);
    track(images, stream);
    track(hist, stream);
    track(ranks, stream);
    track(fragments, stream);
    track(counts, stream);
    track(offsets, stream);
    track(order, stream);
    dsv41_router_plan_launch(stream.stream(), u32(b), ptr(x), ptr(bias), ptr(ids), ptr(w),
                             ptr(live), m, u32(e), f32(factor), ptr(alt), ptr(images), ptr(hist),
                             ptr(ranks), ptr(fragments), ptr(counts), ptr(offsets), ptr(order));
}
#endif
#ifdef DSV41_SCHEDULE
void qli_metadata(int64_t batch, int64_t cores, const at::Tensor &cu, const at::Tensor &lengths,
                  const at::Tensor &residual, int64_t ratio, const at::Tensor &out) {
    for (const auto &t : {cu, lengths, residual, out})
        TORCH_CHECK(t.device().is_cpu() && t.scalar_type() == at::kInt && t.is_contiguous(),
                    "QLI metadata requires CPU INT32 tensors");
    TORCH_CHECK(batch >= 0 && batch <= INT32_MAX && cores > 0 && cores <= 36 &&
                    cu.numel() == batch + 1 && lengths.numel() == batch &&
                    residual.numel() == batch && out.numel() == 1024 && (ratio == 1 || ratio == 2),
                "invalid QLI metadata shape");
    int rc = dsv41_qli_metadata(batch, cores, cu.data_ptr<int32_t>(), lengths.data_ptr<int32_t>(),
                                residual.data_ptr<int32_t>(), ratio,
                                reinterpret_cast<uint32_t *>(out.data_ptr<int32_t>()));
    TORCH_CHECK(rc == 0, "QLI schedule failed: ", rc);
}
#endif
} // namespace
void register_native(torch::Library &m) {
#ifdef DSV41_CED
    m.def("ced_metadata(Tensor cu, Tensor(a!) row_map, Tensor(a!) requests, Tensor(a!) tail_cu, "
          "Tensor(a!) live, int batch, int window, int capacity) -> ()",
          &ced_metadata);
#endif
#ifdef DSV41_CED
    m.def("ced_copy(int blocks, Tensor source, Tensor row_map, Tensor(a!) output, int map_rows, "
          "int source_rows, int output_rows, int row_bytes, int row_group, int scatter, int "
          "fill_byte) -> ()",
          &ced_copy);
#endif
#ifdef DSV41_COMPRESSOR
    m.def("compressor_prepare(int blocks, Tensor kv, Tensor? scores, Tensor gamma, Tensor cu, "
          "Tensor requests, Tensor pending, Tensor lengths, Tensor(a!) pooled, Tensor(a!) latent, "
          "Tensor(a!) positions, Tensor(a!) rope_positions, Tensor(a!) starts, int tokens, int "
          "batches, int slots, int ratio) -> ()",
          &compressor_prepare);
#endif
#ifdef DSV41_COMPRESSOR
    m.def("compressor_commit(int blocks, Tensor kv, Tensor? scores, Tensor cu, Tensor requests, "
          "Tensor starts, Tensor accepted, Tensor(a!) pending, Tensor(a!) lengths, Tensor(a!) "
          "positions, Tensor(a!) rope_positions, Tensor(a!) status, int batches, int slots, int "
          "ratio) -> ()",
          &compressor_commit);
#endif
#ifdef DSV41_DSPARK_SCHEDULE
    m.def("dspark_schedule_prepare(int blocks, Tensor confidence, Tensor(a!) survival, int rows, "
          "int gamma, int columns, int stride, float eps) -> ()",
          &dspark_schedule_prepare);
#endif
#ifdef DSV41_DSPARK_SCHEDULE
    m.def("dspark_schedule_finish(int blocks, Tensor survival, Tensor(a!) output, int rows, int "
          "columns, int stride, int budget, int minimum, int maximum) -> ()",
          &dspark_schedule_finish);
#endif
#ifdef DSV41_ENGRAM
    m.def("engram(int blocks, Tensor codes, Tensor scales, Tensor ids, Tensor(a!) out, Tensor "
          "tables, Tensor groups, int rows, int vocab) -> ()",
          &engram);
#endif
#ifdef DSV41_ENGRAM_OPS
    m.def(
        "engram_hash(int blocks, Tensor ids, Tensor pos, Tensor cu, Tensor slots, Tensor history, "
        "Tensor active, Tensor map, Tensor mult, Tensor primes, Tensor offsets, Tensor(a!) out, "
        "int rows, int batch, int history_rows, int vocab, int pad, int image, int mm_shift) -> ()",
        &engram_hash);
#endif
#ifdef DSV41_ENGRAM_OPS
    m.def("engram_commit(int blocks, Tensor ids, Tensor cu, Tensor slots, Tensor accepted, "
          "Tensor(a!) history, int rows, int batch, int history_rows) -> ()",
          &engram_commit);
#endif
#ifdef DSV41_ENGRAM_OPS
    m.def("engram_gate(int blocks, Tensor hidden, Tensor kv, Tensor qw, Tensor kw, Tensor active, "
          "Tensor(a!) output, int tokens, int D, int branches, float inv_sqrt_hidden) -> ()",
          &engram_gate);
#endif
#ifdef DSV41_FP8_WEIGHT
    m.def("fp8_weight(int blocks, Tensor codes, Tensor scales, Tensor(a!) out, Tensor lut, Tensor "
          "groups, int rows, int cols) -> ()",
          &fp8_weight);
#endif
#ifdef DSV41_MHC
    m.def("mhc_reduce_stats(int blocks, Tensor projection, Tensor squares, Tensor scale, Tensor "
          "base, Tensor(a!) pre, Tensor(a!) post, Tensor(a!) comb, int rows, int padded_rows, int "
          "splits, int width, float rms_eps) -> ()",
          &mhc_reduce_stats);
#endif
#ifdef DSV41_MXFP4_PREFILL
    m.def("mxfp4_decode(int blocks, Tensor packed, Tensor(a!) gateup, Tensor(a!) down, Tensor "
          "metadata, int segments) -> ()",
          &mxfp4_decode);
#endif
#ifdef DSV41_MXFP4_PREFILL
    m.def("mxfp4_gather(int blocks, Tensor x, Tensor order, Tensor(a!) out, int first, int rows, "
          "int hidden, int topk) -> ()",
          &mxfp4_gather);
#endif
#ifdef DSV41_MXFP4_PREFILL
    m.def("mxfp4_activate(int blocks, Tensor gu, Tensor(a!) out, int rows, int inter, float limit) "
          "-> ()",
          &mxfp4_activate);
#endif
#ifdef DSV41_MXFP4_PREFILL
    m.def("mxfp4_scatter(int blocks, Tensor x, Tensor order, Tensor weights, Tensor(a!) out, int "
          "first, int rows, int hidden, int topk) -> ()",
          &mxfp4_scatter);
#endif
#ifdef DSV41_POSITION_QUANT
    m.def(
        "position_quant(int blocks, Tensor x, Tensor? cos, Tensor? sin, Tensor(a!) y, Tensor(a!)? "
        "scales, Tensor tables, int rows, int heads, int dim, int mode, bool inverse) -> ()",
        &position_quant);
#endif
#ifdef DSV41_POSITION_QUANT
    m.def("cache_scatter(int blocks, Tensor values, Tensor? scales, Tensor slots, Tensor(a!) "
          "cache, Tensor(a!)? cache_scales, int rows, int capacity, int dim, int dtype) -> ()",
          &cache_scatter);
#endif
#ifdef DSV41_POSITION_QUANT
    m.def("rope_cache_gather(int blocks, Tensor cos_cache, Tensor sin_cache, Tensor positions, "
          "Tensor? input_slots, Tensor(a!) cos_out, Tensor(a!) sin_out, Tensor(a!) valid_out, "
          "Tensor(a!)? slots_out, int rows, int cache_rows) -> ()",
          &rope_cache_gather);
#endif
#ifdef DSV41_QLI
    m.def("qli(int blocks, int[] config, Tensor q, Tensor k, Tensor w, Tensor qs, Tensor ks, "
          "Tensor cu, Tensor lengths, Tensor residual, Tensor pages, Tensor metadata, Tensor? "
          "candidates, Tensor(a!) indices, Tensor(a!)? candidate_out, Tensor(a!) workspace) -> ()",
          &qli);
#endif
#ifdef DSV41_ROUTER
    m.def("router(int b, Tensor x, Tensor? bias, Tensor(a!) ids, Tensor(a!) w, Tensor? live, int "
          "m, int e, float factor) -> ()",
          &router);
#endif
#ifdef DSV41_ROUTER
    m.def("router_vl(int b, Tensor x, Tensor? bias, Tensor(a!) ids, Tensor(a!) w, Tensor? live, "
          "int m, int e, float factor, Tensor alt, Tensor images) -> ()",
          &router_vl);
#endif
#ifdef DSV41_ROUTER
    m.def("router_plan(int b, Tensor x, Tensor? bias, Tensor(a!) ids, Tensor(a!) w, Tensor? live, "
          "int m, int e, float factor, Tensor? alt, Tensor? images, Tensor(a!) hist, Tensor(a!) "
          "ranks, Tensor(a!) fragments, Tensor(a!) counts, Tensor(a!) offsets, Tensor(a!) order) "
          "-> ()",
          &router_plan);
#endif
#ifdef DSV41_SCHEDULE
    m.def("qli_metadata(int batch, int cores, Tensor cu, Tensor lengths, Tensor residual, int "
          "ratio, Tensor(a!) out) -> ()",
          &qli_metadata);
#endif
}
} // namespace dsv41
