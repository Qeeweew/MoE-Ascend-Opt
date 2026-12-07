#include "torch.h"
#include "launch.h"
#include "format.h"
#include "jit.h"

namespace native_host {
namespace {
class DecodePlan : public torch::CustomClassHolder {
    int64_t hidden_, intermediate_, bytes_, segments_;
    uint64_t task_blocks_ = 0;
    int device_;
    std::shared_ptr<native_jit::Kernel> kernel_;

  public:
    DecodePlan(std::vector<int64_t> layout, int64_t hidden, int64_t intermediate, int64_t device,
               int64_t workers)
        : hidden_(hidden), intermediate_(intermediate), bytes_(0), segments_(layout.size() / 7),
          device_(device) {
        TORCH_CHECK(hidden > 0 && hidden % 256 == 0 && intermediate > 0 && intermediate % 32 == 0 &&
                        hidden <= UINT32_MAX / sizeof(uint16_t) &&
                        intermediate <= UINT32_MAX / sizeof(uint16_t) &&
                        __int128(3) * hidden * intermediate <= INT64_MAX && device >= 0 &&
                        device <= INT16_MAX && !layout.empty() && layout.size() % 7 == 0,
                    "invalid CPU packed projection layout");
        std::vector<std::pair<int64_t, int64_t>> coverage[2];
        for (size_t i = 0; i < layout.size(); i += 7) {
            const auto n = layout[i], k = layout[i + 1], vo = layout[i + 2], so = layout[i + 3];
            const auto dest = layout[i + 4], base = layout[i + 5], stride = layout[i + 6];
            TORCH_CHECK(n > 0 && n % 8 == 0 && k > 0 && k % 32 == 0 && vo == bytes_ &&
                            __int128(vo) + __int128(n) * k / 2 == so && so <= INT64_MAX &&
                            (dest == 0 || dest == 1) &&
                            stride == (dest == 0 ? hidden : intermediate),
                        "invalid compact projection record");
            const __int128 end = __int128(base) + __int128(n - 1) * stride + k;
            const __int128 capacity =
                dest == 0 ? __int128(2) * intermediate * hidden : __int128(hidden) * intermediate;
            TORCH_CHECK(base >= 0 && end <= capacity &&
                            __int128(so) + __int128(n) * k / 32 <= INT64_MAX,
                        "projection output/packed extent overflow");
            if (dest == 0) {
                TORCH_CHECK(k == hidden && base % hidden == 0, "gate/up must cover complete rows");
                coverage[0].emplace_back(base / hidden, base / hidden + n);
            } else {
                TORCH_CHECK(n == hidden && base < intermediate,
                            "down must cover complete column shards");
                coverage[1].emplace_back(base, base + k);
            }
            task_blocks_ = std::max(task_blocks_, uint64_t(n / mxfp4_prefill::kDecodeRows) *
                ((k + mxfp4_prefill::kDecodeColumns - 1) / mxfp4_prefill::kDecodeColumns));
            bytes_ = int64_t(__int128(so) + __int128(n) * k / 32);
        }
        for (int dest = 0; dest < 2; ++dest) {
            std::sort(coverage[dest].begin(), coverage[dest].end());
            int64_t cursor = 0;
            for (const auto &[begin, end] : coverage[dest]) {
                TORCH_CHECK(begin == cursor, "projection shards overlap or leave gaps");
                cursor = end;
            }
            TORCH_CHECK(cursor == (dest == 0 ? 2 * intermediate : intermediate),
                        "incomplete projection coverage");
        }
        c10_npu::NPUGuard guard(c10::Device(c10::DeviceType::PrivateUse1, device_));
        const auto capacity = core_count(device_);
        TORCH_CHECK(workers >= 0 && workers <= capacity, "invalid decode worker budget");
        kernel_ = mxfp4_prefill::make_decode_entry(layout, u32(workers ? workers : capacity));
        kernel_->prepare();
    }
    int64_t byte_size() const {
        return bytes_;
    }
    int64_t segments() const {
        return segments_;
    }
    void decode(const at::Tensor &packed, const at::Tensor &gateup, const at::Tensor &down) {
        const c10::Device device(c10::DeviceType::PrivateUse1, device_);
        check(packed, at::kByte, device, {bytes_});
        check(gateup, at::kBFloat16, device, {2 * intermediate_, hidden_});
        check(down, at::kBFloat16, device, {hidden_, intermediate_});
        disjoint({gateup, down}, {packed});
        c10_npu::NPUGuard guard(device);
        auto stream = c10_npu::getCurrentNPUStream(device_);
        for (const auto &tensor : {packed, gateup, down})
            record(tensor, stream);
        kernel_->launch_persistent(stream.stream(), task_blocks_, ptr(packed), ptr(gateup), ptr(down));
    }
};
void mxfp4_gather(const at::Tensor &x, const at::Tensor &order, const at::Tensor &out,
                  int64_t first) {
    const auto device = x.device();
    check(x, at::kBFloat16, device);
    check(order, at::kInt, device);
    check(out, at::kBFloat16, device);
    TORCH_CHECK_VALUE(x.dim() == 2 && out.dim() == 2 && x.size(1) > 0 && x.size(1) % 16 == 0 &&
                          out.size(1) == x.size(1) && order.dim() == 1 &&
                          (!x.size(0) || order.numel() % x.size(0) == 0) && first >= 0 &&
                          first + out.size(0) <= order.numel(),
                      "invalid gather shape or route interval");
    disjoint({out}, {x, order});
    if (!out.size(0))
        return;

    const int64_t blocks = core_count(x.get_device());
    const int64_t rows = out.size(0);
    const int64_t hidden = x.size(1);
    const int64_t topk = x.size(0) ? order.numel() / x.size(0) : 1;

    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    track(x, stream);
    track(order, stream);
    track(out, stream);
    dsv41_mxfp4_gather_launch(stream.stream(), u32(blocks), ptr(x), ptr(order), ptr(out), first,
                              rows, hidden, topk);
}
void mxfp4_activate(const at::Tensor &gu, const at::Tensor &out, double limit) {
    const auto device = gu.device();
    check(gu, at::kBFloat16, device);
    check(out, at::kBFloat16, device);
    TORCH_CHECK_VALUE(gu.dim() == 2 && out.dim() == 2 && gu.size(0) == out.size(0) &&
                          gu.size(1) == 2 * out.size(1) && out.size(1) > 0 &&
                          out.size(1) % 32 == 0 && std::isfinite(limit),
                      "invalid activation shape/clamp");
    disjoint({out}, {gu});
    if (!gu.size(0))
        return;

    const int64_t blocks = core_count(gu.get_device());
    const int64_t rows = gu.size(0);
    const int64_t inter = out.size(1);

    c10_npu::NPUGuard guard(gu.device());
    auto stream = c10_npu::getCurrentNPUStream(gu.get_device());
    track(gu, stream);
    track(out, stream);
    dsv41_mxfp4_activate_launch(stream.stream(), u32(blocks), ptr(gu), ptr(out), rows, inter,
                                f32(limit));
}
void mxfp4_scatter(const at::Tensor &x, const at::Tensor &order, const at::Tensor &weights,
                   const at::Tensor &out, int64_t first) {
    const auto device = x.device();
    const bool is_fp16 = (x.scalar_type() == at::kHalf);
    check(x, is_fp16 ? at::kHalf : at::kBFloat16, device);
    check(order, at::kInt, device);
    check(weights, at::kFloat, device);
    check(out, at::kFloat, device);
    TORCH_CHECK_VALUE(x.dim() == 2 && out.dim() == 2 && weights.dim() == 2 && x.size(1) > 0 &&
                          x.size(1) % 16 == 0 && out.size(1) == x.size(1) &&
                          weights.size(0) == out.size(0) && weights.size(1) > 0 &&
                          order.dim() == 1 && order.numel() == weights.numel() && first >= 0 &&
                          first + x.size(0) <= order.numel(),
                      "invalid scatter shape or route interval");
    disjoint({out}, {x, order, weights});
    if (!x.size(0))
        return;

    const int64_t blocks = core_count(x.get_device());
    const int64_t rows = x.size(0);
    const int64_t hidden = x.size(1);
    const int64_t topk = weights.size(1);

    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    track(x, stream);
    track(order, stream);
    track(weights, stream);
    track(out, stream);
    if (is_fp16) {
        dsv41_mxfp4_scatter_fp16_launch(stream.stream(), u32(blocks), ptr(x), ptr(order),
                                        ptr(weights), ptr(out), first, rows, hidden, topk);
    } else {
        dsv41_mxfp4_scatter_launch(stream.stream(), u32(blocks), ptr(x), ptr(order), ptr(weights),
                                   ptr(out), first, rows, hidden, topk);
    }
}
} // namespace
TORCH_LIBRARY_FRAGMENT(moe_offload, m) {
    m.class_<DecodePlan>("Mxfp4DecodePlan")
        .def(torch::init<std::vector<int64_t>, int64_t, int64_t, int64_t, int64_t>())
        .def("byte_size", &DecodePlan::byte_size)
        .def("segments", &DecodePlan::segments)
        .def("decode", &DecodePlan::decode);
    m.def("precompile_mxfp4_prefill(str stage, int workers=0, int hidden=0, int intermediate=0, "
          "int[] layout=[], int width=0, int topk=0) -> ()",
          [](const std::string &stage, int64_t workers, int64_t hidden, int64_t intermediate,
             std::vector<int64_t> layout, int64_t width, int64_t topk) {
              const auto device = c10_npu::current_device();
              if (stage == "decode") {
                  DecodePlan plan(std::move(layout), hidden, intermediate, device, workers);
              } else {
                  const auto capacity = core_count(device);
                  TORCH_CHECK(workers >= 0 && workers <= capacity && width > 0 &&
                                  ((stage == "gather" || stage == "scatter" ||
                                    stage == "scatter_fp16")
                                       ? topk > 0
                                       : stage == "activate"),
                              "invalid actual prefill route geometry");
                  const auto operation = stage == "gather"         ? mxfp4_prefill::Stage::Gather
                                         : stage == "scatter"      ? mxfp4_prefill::Stage::Scatter
                                         : stage == "scatter_fp16" ? mxfp4_prefill::Stage::ScatterFp16
                                                                   : mxfp4_prefill::Stage::Activate;
                  mxfp4_prefill::route_entry(operation, width, stage == "activate" ? 0 : topk,
                                             u32(workers ? workers : capacity))
                      .prepare();
              }
          });
    m.def("prepare_mxfp4_gather(Tensor x, Tensor order, Tensor out, int first) -> ()",
          [](const at::Tensor &x, const at::Tensor &order, const at::Tensor &out, int64_t first) {
              native_jit::PrepareOnlyScope prepare;
              mxfp4_gather(x, order, out, first);
          });
    m.def("prepare_mxfp4_activate(Tensor gu, Tensor out, float limit) -> ()",
          [](const at::Tensor &gu, const at::Tensor &out, double limit) {
              native_jit::PrepareOnlyScope prepare;
              mxfp4_activate(gu, out, limit);
          });
    m.def("prepare_mxfp4_scatter(Tensor x, Tensor order, Tensor weights, Tensor out, int first) -> "
          "()",
          [](const at::Tensor &x, const at::Tensor &order, const at::Tensor &weights,
             const at::Tensor &out, int64_t first) {
              native_jit::PrepareOnlyScope prepare;
              mxfp4_scatter(x, order, weights, out, first);
          });
    m.def("mxfp4_gather(Tensor x, Tensor order, Tensor(a!) out, int first) -> ()", &mxfp4_gather);
    m.def("mxfp4_activate(Tensor gu, Tensor(a!) out, float limit) -> ()", &mxfp4_activate);
    m.def("mxfp4_scatter(Tensor x, Tensor order, Tensor weights, Tensor(a!) out, int first) -> ()",
          &mxfp4_scatter);
}
} // namespace native_host

#include "torch.h"
#include "launch.h"
#include "format.h"
namespace native_host {
namespace {
// Submit one complete expert while the GIL is released by the dispatcher.
// Ascend C kernels use prepared DeepJIT entries; GEMMs dispatch through Torch-NPU.
void prefill_expert(const at::Tensor &x, const at::Tensor &order, const at::Tensor &routing,
                    at::Tensor &output, const at::Tensor &gu, const at::Tensor &down,
                    at::Tensor &gathered, at::Tensor &gateup, at::Tensor &activated, at::Tensor &y,
                    int64_t first, int64_t count, double limit) {
    const int64_t cores = core_count(x.get_device());

    TORCH_CHECK(cores > 0 && cores <= UINT32_MAX, "invalid vector core count");
    TORCH_CHECK(x.dim() == 2 && routing.dim() == 2 && gathered.dim() == 2 && down.dim() == 2,
                "invalid prefill tensor ranks");
    const int64_t h = x.size(1), inter = down.size(1), topk = routing.size(1),
                  tile = gathered.size(0);
    TORCH_CHECK(tile > 0 && count >= 0 && first >= 0 && first <= order.numel() &&
                    count <= order.numel() - first && routing.size(0) == x.size(0) && topk > 0 &&
                    order.numel() == routing.numel(),
                "invalid prefill route interval");
    auto check = [&](const at::Tensor &t, at::ScalarType type, at::IntArrayRef shape) {
        TORCH_CHECK(t.device() == x.device() && t.device().type() == c10::DeviceType::PrivateUse1 &&
                        t.scalar_type() == type && t.is_contiguous() && t.sizes() == shape,
                    "invalid prefill workspace tensor");
    };
    check(x, at::kBFloat16, {x.size(0), h});
    check(order, at::kInt, {routing.numel()});
    check(routing, at::kFloat, {x.size(0), topk});
    check(output, at::kFloat, {x.size(0), h});
    check(gu, at::kBFloat16, {2 * inter, h});
    check(down, at::kBFloat16, {h, inter});
    check(gathered, at::kBFloat16, {tile, h});
    check(gateup, at::kBFloat16, {tile, 2 * inter});
    check(activated, at::kBFloat16, {tile, inter});
    check(y, at::kBFloat16, {tile, h});
    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    for (const auto &tensor : {x, order, routing, output, gu, down, gathered, gateup, activated, y})
        record(tensor, stream);
    auto gu_t = gu.t(), down_t = down.t();
    for (int64_t offset = 0; offset < count; offset += tile) {
        const int64_t rows = std::min(tile, count - offset);
        // stream() must flush Torch's host task queue after each mm_out.
        dsv41_mxfp4_gather_launch(
            stream.stream(), uint32_t(cores), static_cast<uint8_t *>(x.data_ptr()),
            static_cast<uint8_t *>(order.data_ptr()), static_cast<uint8_t *>(gathered.data_ptr()),
            first + offset, rows, h, topk);
        auto gx = gathered.narrow(0, 0, rows), go = gateup.narrow(0, 0, rows);
        at::mm_out(go, gx, gu_t);
        dsv41_mxfp4_activate_launch(
            stream.stream(), uint32_t(cores), static_cast<uint8_t *>(gateup.data_ptr()),
            static_cast<uint8_t *>(activated.data_ptr()), rows, inter, float(limit));
        auto ax = activated.narrow(0, 0, rows), yo = y.narrow(0, 0, rows);
        at::mm_out(yo, ax, down_t);
        dsv41_mxfp4_scatter_launch(
            stream.stream(), uint32_t(cores), static_cast<uint8_t *>(y.data_ptr()),
            static_cast<uint8_t *>(order.data_ptr()), static_cast<uint8_t *>(routing.data_ptr()),
            static_cast<uint8_t *>(output.data_ptr()), first + offset, rows, h, topk);
    }
}
} // namespace
TORCH_LIBRARY_FRAGMENT(moe_offload, m) {
    m.def("mxfp4_packed_abi() -> int", []() -> int64_t { return 4; });
    m.def("mxfp4_prefill_expert(Tensor x, Tensor order, Tensor routing, Tensor(a!) output, Tensor "
          "gu, Tensor down, Tensor(b!) gathered, Tensor(c!) gateup, Tensor(d!) activated, "
          "Tensor(e!) y, int first, int count, float limit) -> ()",
          &prefill_expert);
}
} // namespace native_host
