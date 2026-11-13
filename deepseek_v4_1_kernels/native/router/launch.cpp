#include "launch.h"
#include "layout.h"
#include "actual_entry.h"
#include "torch.h"
namespace {
enum class Stage : uint64_t { TopK, Histogram, Local, Fragments, Compact };
using router::Plan;
native_jit::Kernel &entry(Stage stage, const Plan &p) {
    static thread_local native_jit::ActualEntries<6> entries;
    return entries.get(
        {uint64_t(stage), p.experts, p.topk, p.workers, uint64_t(p.dp_stride > 0),
         uint64_t(p.dp_int64)},
        [&] {
            std::vector<std::string> flags{"--cce-auto-sync=off"};
            auto field = [&](const char *name, uint64_t value) {
                flags.emplace_back(std::string("-DROUTER_") + name + "=" + std::to_string(value));
            };
            field("EXPERTS", p.experts);
            field("TOP_K", p.topk);
            field("WORKERS", p.workers);
            field("HAS_DP", p.dp_stride > 0);
            field("DP_INT64", p.dp_int64);
            const char *tag;
            if (stage == Stage::Fragments) {
                tag = "router_fragments";
                field("FRAGMENTS", 1);
            } else if (stage == Stage::Compact) {
                tag = "router_compact";
                field("COMPACT", 1);
            } else {
                tag = stage == Stage::TopK    ? "router_topk"
                      : stage == Stage::Local ? "router_local"
                                              : "router_histogram";
                field("TOPK", 1);
                field("PLAN", stage != Stage::TopK);
                field("LOCAL", stage == Stage::Local);
            }
            return std::make_unique<native_jit::Kernel>(tag, "router/router.asc", flags, p.workers);
        });
}
bool local_plan(const Plan &p, bool metadata) {
    return metadata && p.rows <= router_layout::tile_rows(p.experts, p.topk, true);
}
void prepare_plan(const Plan &p, bool grouped, bool metadata) {
    if (!grouped)
        entry(Stage::TopK, p).prepare();
    else if (local_plan(p, metadata)) {
        auto local = p;
        local.workers = 1;
        entry(Stage::Local, local).prepare();
    } else {
        entry(Stage::Histogram, p).prepare();
        auto buckets = p;
        buckets.dp_stride = 0;
        buckets.dp_int64 = false;
        entry(Stage::Fragments, buckets).prepare();
        entry(Stage::Compact, buckets).prepare();
    }
}
} // namespace
extern "C" void dsv41_router_launch(void *stream, const router::Sources &s, const Plan &p,
                                    float factor, bool grouped) {
    const auto task_blocks = router_layout::task_blocks(p.rows, p.experts, p.topk, p.workers);
    if (!grouped) {
        entry(Stage::TopK, p)
            .launch_persistent(stream, task_blocks, s.logits, s.bias, s.ids, s.weights, s.live, s.alternate,
                               s.images, s.dp_counts, factor, p.rows, p.dp_stride);
    } else if (local_plan(p, s.metadata != nullptr)) {
        auto local = p;
        local.workers = 1;
        entry(Stage::Local, local)
            .launch_persistent(stream, 1, s.logits, s.bias, s.ids, s.weights, s.live, s.alternate,
                               s.images, s.dp_counts, s.histogram, s.ranks, s.counts, s.offsets,
                               s.order, s.metadata, factor, p.rows, p.dp_stride);
    } else {
        entry(Stage::Histogram, p)
            .launch_persistent(stream, task_blocks, s.logits, s.bias, s.ids, s.weights, s.live, s.alternate,
                               s.images, s.dp_counts, s.histogram, s.ranks, factor, p.rows, p.dp_stride);
        auto buckets = p;
        buckets.dp_stride = 0;
        buckets.dp_int64 = false;
        entry(Stage::Fragments, buckets)
            .launch_persistent(stream, task_blocks, s.ids, s.ranks, s.histogram, s.fragments, s.counts,
                               s.offsets, s.metadata, p.rows);
        entry(Stage::Compact, buckets)
            .launch_persistent(stream, p.experts, s.histogram, s.fragments, s.offsets, s.order, p.rows);
    }
}
TORCH_LIBRARY_FRAGMENT(dsv41, m) {
    m.def("precompile_router(int rows, int experts, int topk, int workers, bool plan=False, "
          "bool metadata=False, int dp_stride=0, bool dp_int64=False) -> ()",
          [](int64_t rows, int64_t experts, int64_t topk, int64_t workers, bool plan, bool metadata,
             int64_t dp_stride, bool dp_int64) {
              TORCH_CHECK(rows >= 0 && experts > 0 && experts % 64 == 0 && experts <= UINT32_MAX &&
                              topk > 0 && topk <= experts && workers > 0 &&
                              workers <= native_host::core_count(c10_npu::current_device()) &&
                              dp_stride >= 0 && (!dp_stride || rows % dp_stride == 0) &&
                              (!metadata || plan),
                          "invalid actual router geometry");
              TORCH_CHECK(router_layout::histogram_bytes(experts) +
                                  uint64_t(router_layout::kExpertAdmissionSpans * experts +
                                           router_layout::kTopKAdmissionSpans * topk) *
                                      sizeof(float) <=
                              arch2201::kUbBytes,
                          "router UB resource budget exceeded");
              prepare_plan({rows, dp_stride, uint32_t(experts), uint32_t(topk), uint32_t(workers),
                            dp_stride && dp_int64},
                           plan, metadata);
          });
}
