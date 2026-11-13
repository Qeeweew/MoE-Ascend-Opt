#include "launch.h"
#include "actual_entry.h"
#include "conversion.h"
#include "torch.h"
namespace {
enum class Stage : uint64_t { Gather, Combine, Partition };
native_jit::Kernel &entry(Stage stage, uint64_t rows, uint64_t hidden, uint64_t topk,
                          uint64_t workers) {
    static thread_local native_jit::ActualEntries<5> entries;
    const uint64_t capacity = stage == Stage::Partition ? 0
        : rows >= 4 * workers ? moe_routes::kBandwidthCapacity : moe_routes::kLatencyCapacity;
    return entries.get({uint64_t(stage), capacity, stage == Stage::Partition ? 0 : hidden, topk, workers}, [&] {
        std::vector<std::string> flags{"--cce-auto-sync=off"};
        auto field = [&](const char *name, uint64_t value) {
            flags.emplace_back(std::string("-DMOE_ROUTES_") + name + "=" + std::to_string(value));
        };
        field("WORKERS", workers);
        const char *tag;
        if (stage == Stage::Partition) {
            tag = "route_partition";
            field("PARTITION", 1);
            field("EXPERTS", topk);
        } else {
            tag = stage == Stage::Gather ? "route_gather" : "route_combine";
            field(stage == Stage::Gather ? "GATHER" : "COMBINE", 1);
            field("HIDDEN", hidden);
            field("TOPK", topk);
            // Preserve the qualified four-rows-per-actor capacity policy.
            field("CAPACITY", capacity);
        }
        return std::make_unique<native_jit::Kernel>(tag, "moe_routes/moe_routes.asc", flags,
                                                    uint32_t(workers));
    });
}
} // namespace
extern "C" void dsv41_route_gather(void *stream, uint32_t blocks, void *x, void *order, void *meta,
                                   void *out, void *inverse, int64_t rows, int64_t hidden,
                                   int64_t topk, int64_t output_rows) {
    const uint64_t capacity = rows >= 4 * blocks
        ? moe_routes::kBandwidthCapacity : moe_routes::kLatencyCapacity;
    if (hidden)
        entry(Stage::Gather, rows, hidden, topk, blocks)
            .launch_persistent(stream, uint64_t(output_rows) * ((hidden + capacity - 1) / capacity), x, order, meta, out, inverse, rows);
}
extern "C" void dsv41_route_combine(void *stream, uint32_t blocks, void *x, void *inverse,
                                    void *ids, void *weights, void *out, int64_t rows,
                                    int64_t hidden, int64_t topk) {
    const uint64_t capacity = rows >= 4 * blocks
        ? moe_routes::kBandwidthCapacity : moe_routes::kLatencyCapacity;
    if (hidden)
        entry(Stage::Combine, rows, hidden, topk, blocks)
            .launch_persistent(stream, uint64_t(rows) * ((hidden + capacity - 1) / capacity), x, inverse, ids, weights, out, rows);
}
extern "C" void dsv41_route_partition(void *stream, uint32_t blocks, void *ids, void *offsets,
                                      void *order, void *local_ids, void *counts,
                                      void *local_offsets, void *local_order, void *metadata,
                                      int64_t slots, int64_t first, int64_t experts) {
    entry(Stage::Partition, slots, first, experts, blocks)
        .launch_persistent(stream, 1 + (slots + moe_routes::kRouteChunkElements - 1) /
                                       moe_routes::kRouteChunkElements, ids, offsets, order, local_ids, counts, local_offsets,
                           local_order, metadata, slots, first);
}
TORCH_LIBRARY_FRAGMENT(dsv41, m) {
    m.def("precompile_moe_routes(str stage, int workers, int rows=0, int hidden=0, int topk=0, "
          "int slots=0, int first=0, int experts=0) -> ()",
          [](const std::string &stage, int64_t workers, int64_t rows, int64_t hidden, int64_t topk,
             int64_t slots, int64_t first, int64_t experts) {
              TORCH_CHECK(workers > 0 && workers <= native_host::core_count(c10_npu::current_device()),
                          "invalid actual worker plan");
              if (stage == "partition") {
                  TORCH_CHECK(workers > 1 && slots >= 0 && first >= 0 && experts > 0,
                              "EP partition needs a metadata actor and at least one route actor");
                  entry(Stage::Partition, slots, first, experts, workers).prepare();
              } else {
                  TORCH_CHECK((stage == "gather" || stage == "combine") && rows > 0 && hidden > 0 &&
                                  topk > 0,
                              "invalid conversion geometry");
                  entry(stage == "gather" ? Stage::Gather : Stage::Combine, rows, hidden, topk,
                        workers)
                      .prepare();
              }
          });
}
