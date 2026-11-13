#include "launch.h"
#include "quantize_params.h"
#include "actual_entry.h"
#include "torch.h"
#include <algorithm>
#include <torch/library.h>
namespace {
using Arguments = w8a8::Arguments;
enum class Flow : uint32_t { Quantize, Blocked, Split, SingleA, Macro, Rolling };
using Entries = native_jit::ActualEntries<11>;
const char *name(Flow f) {
    switch (f) {
    case Flow::Quantize:
        return "quantize";
    case Flow::Blocked:
        return "blocked";
    case Flow::Split:
        return "split";
    case Flow::SingleA:
        return "single_a";
    case Flow::Macro:
        return "macro";
    case Flow::Rolling:
        return "rolling";
    }
    TORCH_CHECK(false, "unknown W8A8 dataflow");
}
native_jit::Kernel &entry(Flow f, const Arguments &a, uint32_t workers, uint32_t qrows = 0) {
    static thread_local Entries entries;
    // Macro imports one group per panel; Arguments.pack is an unrelated
    // blocked-policy value and must not create redundant macro binaries.
    const uint32_t panel_groups = f == Flow::Macro ? 1 : a.pack;
    const Entries::Key key{uint32_t(f), a.k, a.n, a.batches, a.group_size,
                           a.bm, a.bn, panel_groups, a.nz, qrows, workers};
    return entries.get(key, [&] {
        std::string tag = std::string("w8a8_") + name(f);
        for (auto value : key)
            tag += "_" + std::to_string(value);
        std::vector<std::string> flags{"--cce-auto-sync=off"};
        std::string source = "w8a8/w8a8.asc";
        auto field = [&](const char *n, uint64_t v) {
            flags.push_back(std::string("-DW8A8_") + n + "=" + std::to_string(v));
        };
        field("K", a.k);
        field("N", a.n);
        field("WEIGHT_BATCHES", a.batches);
        field("G", a.group_size);
        field("BM", a.bm);
        field("BN", a.bn);
        field("PACK", panel_groups);
        field("NZ", a.nz);
        field("MACRO", a.macro);
        field("QROWS", qrows);
        field("WORKERS", workers);
        if (f == Flow::Quantize) {
            source = "w8a8/quantize.asc";

        } else if (f == Flow::Macro) {
            source = "w8a8/macro.asc";

        } else if (f == Flow::Rolling) {
            source = "w8a8/rolling.asc";
        } else {
            flags.push_back(std::string("-DW8A8_SPLIT_GROUP=") + (f == Flow::Split ? "1" : "0"));
            flags.push_back(std::string("-DW8A8_SINGLE_A=") + (f == Flow::SingleA ? "1" : "0"));

            if (f == Flow::Blocked && a.group_size == 256 &&
                a.bm != w8a8::kRowSplitTileRows)
                flags.push_back("-DW8A8_GROUP_STAGE=2");
        }
        return std::make_unique<native_jit::Kernel>(tag.c_str(), source.c_str(), std::move(flags),
                                                    workers);
    });
}
// A real one-row-tile dataflow: complete packed K groups and no more output
// tiles than prepared workers. No model/batch whitelist; other jobs retain
// the existing multi-tile paths and their explicit resident/split schedule.
bool rolling_geometry(const Arguments &a, uint32_t workers) {
    const uint64_t tiles = uint64_t(a.n / 256) * a.batches;
    return a.group_size == 256 && a.bm == 16 && a.bn == 256 && a.pack == 2 && a.k <= UINT16_MAX &&
           a.k % 512 == 0 && tiles > 0 && tiles <= workers &&
           uint64_t(a.batches) * a.n <= UINT32_MAX / 2;
}
Flow select(const Arguments &a, uint32_t workers) {
    if (a.macro)
        return Flow::Macro;
    if (a.m <= a.bm && rolling_geometry(a, workers)) {
        // HEAD's ordinary blocked pipeline is faster for a single weight
        // batch occupying the complete worker budget (matched decode ABBA).
        // Retain rolling for underfilled grids and independent batches.
        const uint64_t tiles = uint64_t(a.n / a.bn) * a.batches;
        return a.batches == 1 && tiles == workers ? Flow::Blocked : Flow::Rolling;
    }
    if (w8a8::activation_panel_slots(a) == 1)
        return Flow::SingleA;
    return w8a8::uses_split_group(a) ? Flow::Split : Flow::Blocked;
}
void validate(const Arguments &a, uint32_t workers) {
    TORCH_CHECK(workers > 0 && workers <= INT32_MAX && a.m > 0 && a.k <= UINT16_MAX &&
                    uint64_t(a.batches) * a.k <= UINT32_MAX / 2 &&
                    uint64_t(a.batches) * a.n <= UINT32_MAX / 2 && a.k > 0 && a.n > 0 &&
                    a.batches > 0 && (a.group_size == 128 || a.group_size == 256) &&
                    a.k % a.group_size == 0 && a.n % 128 == 0 && a.bm >= 16 &&
                    (a.bm <= 64 || a.bm == 128) && a.bm % 16 == 0 && (a.bn == 128 || a.bn == 256) &&
                    a.n % a.bn == 0 && a.pack > 0 && a.pack <= 8 && a.pack * a.group_size <= 2048,
                "invalid actual W8A8 geometry/plan");
    const uint64_t l1_bytes =
        a.macro ? uint64_t(4) * (a.bm + a.bn) * a.group_size : w8a8::l1_bytes(a);
    const uint64_t ub_bytes = a.macro ? w8a8::MacroVectorLayout(a.bm, a.bn).bytes
                                      : w8a8::BlockedVectorLayout(a).total_bytes;
    TORCH_CHECK(l1_bytes <= w8a8::kDirectArenaL1Bytes, "W8A8 plan exceeds physical L1");
    TORCH_CHECK(ub_bytes <= arch2201::kUbBytes, "W8A8 plan exceeds usable UB");
}
} // namespace
extern "C" void dsv41_w8a8_quantize_launch(void *stream, const Arguments &a) {
    const uint32_t rows = a.m <= 8    ? 8
                          : a.m <= 16 ? 16
                                      : w8a8::kQuantCapacityElements / a.group_size;
    Arguments geometry{};
    geometry.m = a.m;
    geometry.k = a.k;
    geometry.batches = a.batches;
    geometry.group_size = a.group_size;
    w8a8::QuantizeSources sources{a.x, a.out, a.as, a.m};
    const uint64_t jobs = uint64_t((a.m + rows - 1) / rows) * (a.k / a.group_size) * a.batches;
    entry(Flow::Quantize, geometry, a.cores, rows).launch_persistent(stream, jobs, sources);
}
extern "C" void dsv41_w8a8_launch(void *stream, const Arguments &a) {
    const uint32_t workers = a.cores;
    const auto flow = select(a, workers);
    auto &kernel = entry(flow, a, workers);
    uint64_t jobs = w8a8::TailWaveSchedule(a).tasks;
    if (flow == Flow::Macro)
        jobs = uint64_t(a.m / (2 * a.bm)) * (a.n / (2 * a.bn)) * a.batches;
    if (flow == Flow::Rolling)
        kernel.launch_persistent(stream, jobs, a.x, a.weight, a.as, a.ws, a.out, a.workspace, a.m);
    else
        kernel.launch_persistent(
            stream, jobs, w8a8::Sources{a.x, a.weight, a.as, a.ws, a.out, a.workspace, a.m});
}
TORCH_LIBRARY_FRAGMENT(dsv41, m) {
    m.def("precompile_w8a8(int rows, int k, int n, int weight_batches, int group_size, bool nz, "
          "int bm, int "
          "bn, "
          "int pack, str dataflow, int quant_rows, int gemm_workers) -> ()",
          [](int64_t rows, int64_t k, int64_t n, int64_t b, int64_t g, bool nz, int64_t bm,
             int64_t bn, int64_t p, const std::string &flow, int64_t qr, int64_t gw) {
              TORCH_CHECK(rows > 0 && k > 0 && n > 0 && b > 0 && k <= INT32_MAX && n <= INT32_MAX &&
                              b <= INT32_MAX && gw > 0 && gw <= INT32_MAX,
                          "positive INT32 weight dimensions/grid required");
              Arguments a{};
              a.m = rows;
              a.k = k;
              a.n = n;
              a.batches = b;
              a.group_size = g;
              a.bm = bm;
              a.bn = bn;
              a.pack = p;
              a.nz = nz;
              a.macro = flow == "macro";
              validate(a, gw);
              TORCH_CHECK(bm != 128 || (bn == 128 && rows % 128 == 0),
                          "128-row plan requires complete row tiles");
              Flow f = Flow::Blocked;
              if (flow == "blocked")
                  f = Flow::Blocked;
              else if (flow == "split") {
                  TORCH_CHECK(w8a8::uses_split_group(a), "invalid split plan");
                  f = Flow::Split;
              } else if (flow == "single_a") {
                  TORCH_CHECK(w8a8::activation_panel_slots(a) == 1, "invalid single-A plan");
                  f = Flow::SingleA;
              } else if (flow == "macro") {
                  TORCH_CHECK(bm == 128 && bn == 128 && p == 1,
                              "macro plan uses 128x128 and one group per panel");
                  f = Flow::Macro;
              } else if (flow == "rolling") {
                  TORCH_CHECK(rolling_geometry(a, gw), "invalid rolling plan");
                  f = Flow::Rolling;
              } else
                  TORCH_CHECK(false, "unknown W8A8 dataflow: ", flow);
              TORCH_CHECK(qr == 8 || qr == 16 || qr == w8a8::kQuantCapacityElements / g,
                          "invalid quantizer plan/grid");
              entry(f, a, gw).prepare();
              Arguments q{};
              q.m = rows;
              q.k = k;
              q.batches = b;
              q.group_size = g;
              entry(Flow::Quantize, q, native_host::core_count(c10_npu::current_device()), qr).prepare();
          });
}
