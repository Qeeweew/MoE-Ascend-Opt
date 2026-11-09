#include "torch.h"
#include "launch.h"
#include "jit.h"
#include "arch2201.h"

namespace native_host {
namespace {
void quantize(const at::Tensor &x, const at::Tensor &q, const at::Tensor &scale,
              int64_t group_size) {
    TORCH_CHECK_VALUE(x.dim() == 2 || x.dim() == 3, "quantize requires [M,K] or [M,B,K]");
    int64_t m = x.size(0), k = x.size(-1), b = x.dim() == 3 ? x.size(1) : 1;
    TORCH_CHECK_VALUE((group_size == 128 || group_size == 256) && m > 0 && k > 0 &&
                          k <= INT32_MAX && k % group_size == 0 && b > 0 && b <= INT32_MAX,
                      "positive M/B, INT32 K, group128/256-aligned K required");
    TORCH_CHECK_VALUE(uint64_t(b) * k <= UINT32_MAX / sizeof(at::BFloat16),
                      "W8A8 quant input byte stride exceeds uint32");
    auto device = x.device();
    check(x, at::kBFloat16, device);
    check(q, at::kChar, device);
    check(scale, at::kHalf, device);
    TORCH_CHECK_VALUE(q.sizes() ==
                          (x.dim() == 3 ? at::IntArrayRef({b, m, k}) : at::IntArrayRef({m, k})),
                      "quantized input requires batch-major [B,M,K]");
    TORCH_CHECK_VALUE(scale.sizes() == (x.dim() == 3 ? at::IntArrayRef({b, k / group_size, m})
                                                     : at::IntArrayRef({k / group_size, m})),
                      "activation scales require group-major [B,K/G,M]");
    disjoint({q, scale}, {x});
    c10_npu::NPUGuard guard(device);
    auto stream = c10_npu::getCurrentNPUStream(device.index());
    for (const auto &t : {x, q, scale})
        record(t, stream);
    w8a8::Arguments a{};
    a.x = reinterpret_cast<uintptr_t>(ptr(x));
    a.out = reinterpret_cast<uintptr_t>(ptr(q));
    a.as = reinterpret_cast<uintptr_t>(ptr(scale));
    a.m = m;
    a.k = k;
    a.batches = b;
    a.group_size = group_size;
    a.cores = core_count(device.index());
    dsv41_w8a8_quantize_launch(stream.stream(), a);
}

void gemm(const at::Tensor &q, const at::Tensor &w, const at::Tensor &as, const at::Tensor &ws,
          const at::Tensor &out, const at::Tensor &workspace, int64_t group_size, int64_t bm,
          int64_t bn, int64_t pack, bool macro) {
    TORCH_CHECK_VALUE(q.dim() == 2 || q.dim() == 3, "GEMM requires [M,K] or [B,M,K]");
    bool batched = q.dim() == 3;
    int64_t m = q.size(batched ? 1 : 0), k = q.size(-1), b = batched ? q.size(0) : 1;
    TORCH_CHECK_VALUE(w.dim() == 2 && w.size(0) % b == 0, "weights require [B*N,K]");
    int64_t n = w.size(0) / b;
    TORCH_CHECK_VALUE((group_size == 128 || group_size == 256) && m > 0 && k > 0 && n > 0 &&
                          k <= INT32_MAX && n <= INT32_MAX && k % group_size == 0 && n % 128 == 0 &&
                          bm >= 16 && (bm <= 64 || bm == 128) && bm % 16 == 0 &&
                          (bn == 128 || bn == 256) && n % bn == 0 && pack > 0 && pack <= 8 &&
                          pack * group_size <= 2048 && (bm != 128 || (bn == 128 && m % 128 == 0)),
                      "invalid bounded W8A8 panel geometry");
    TORCH_CHECK_VALUE(!macro || (bm == w8a8::kMacroTileRows && bn == w8a8::kMacroTileColumns &&
                                 m % (2 * w8a8::kMacroTileRows) == 0 &&
                                 n % (2 * w8a8::kMacroTileColumns) == 0),
                      "macro tiles require complete 256x256 matrices");
    TORCH_CHECK_VALUE(k <= UINT16_MAX && uint64_t(b) * n <= UINT32_MAX / sizeof(at::BFloat16),
                      "W8A8 ND2NZ K stride / output byte stride exceeds hardware fields");
    auto device = q.device();
    check(q, at::kChar, device);
    TORCH_CHECK_VALUE(w.device() == device && w.scalar_type() == at::kChar && w.is_contiguous() &&
                          w.size(1) == k,
                      "contiguous logical [B*N,K] INT8 weight required");
    auto format = at_npu::native::get_npu_format(w);
    TORCH_CHECK_VALUE(format == ACL_FORMAT_FRACTAL_NZ || format == ACL_FORMAT_ND ||
                          format == ACL_FORMAT_NCHW,
                      "INT8 ND or C0=32 NZ weight required");
    check(as, at::kHalf, device);
    TORCH_CHECK_VALUE(as.sizes() == (batched ? at::IntArrayRef({b, k / group_size, m})
                                             : at::IntArrayRef({k / group_size, m})),
                      "AS shape differs");
    check(ws, at::kHalf, device, {k / group_size, b * n});
    check(out, at::kBFloat16, device);
    TORCH_CHECK_VALUE(out.sizes() ==
                          (batched ? at::IntArrayRef({m, b, n}) : at::IntArrayRef({m, n})),
                      "output shape differs");
    check(workspace, at::kHalf, device);
    c10_npu::NPUGuard guard(device);
    auto cores = core_count(device.index(), true);
    w8a8::Arguments a{};
    a.m = m;
    a.k = k;
    a.n = n;
    a.batches = b;
    a.cores = cores;
    a.bm = bm;
    a.bn = bn;
    a.pack = pack;
    a.macro = macro;
    a.group_size = group_size;
    const auto l1_bytes = macro ? 4 * (bm + bn) * group_size : w8a8::l1_bytes(a);
    TORCH_CHECK_VALUE(l1_bytes <= w8a8::kDirectArenaL1Bytes,
                      "W8A8 direct arena exceeds physical L1");
    const auto ub_bytes =
        macro ? w8a8::MacroVectorLayout(bm, bn).bytes : w8a8::BlockedVectorLayout(a).total_bytes;
    TORCH_CHECK_VALUE(ub_bytes <= arch2201::kUbBytes, "W8A8 vector layout needs ", ub_bytes,
                      " UB bytes; the SDK allocation budget is ", arch2201::kUbBytes);
    const int64_t required = cores * w8a8::bridge_elements(a);
    TORCH_CHECK_VALUE(workspace.numel() >= required, "W8A8 bridge requires ", required,
                      " FP16 values");
    disjoint({out, workspace}, {q, w, as, ws});
    auto stream = c10_npu::getCurrentNPUStream(device.index());
    for (const auto &t : {q, w, as, ws, out, workspace})
        record(t, stream);
    a.x = reinterpret_cast<uintptr_t>(ptr(q));
    a.weight = reinterpret_cast<uintptr_t>(ptr(w));
    a.as = reinterpret_cast<uintptr_t>(ptr(as));
    a.ws = reinterpret_cast<uintptr_t>(ptr(ws));
    a.out = reinterpret_cast<uintptr_t>(ptr(out));
    a.workspace = reinterpret_cast<uintptr_t>(ptr(workspace));
    a.nz = format == ACL_FORMAT_FRACTAL_NZ;
    dsv41_w8a8_launch(stream.stream(), a);
}
} // namespace
TORCH_LIBRARY_FRAGMENT(dsv41, m) {
    m.def("prepare_w8a8_quantize(Tensor x, Tensor(a!) q, Tensor(b!) scales, int group_size) -> ()",
          [](const at::Tensor &x, const at::Tensor &q, const at::Tensor &scales, int64_t group) {
              native_jit::PrepareOnlyScope prepare;
              quantize(x, q, scales, group);
          });
    m.def("prepare_w8a8(Tensor q, Tensor weight, Tensor scales, Tensor weight_scales, Tensor(a!) "
          "out, "
          "Tensor(b!) workspace, int group_size, int bm, int bn, int pack, bool macro) -> ()",
          [](const at::Tensor &q, const at::Tensor &weight, const at::Tensor &scales,
             const at::Tensor &weight_scales, const at::Tensor &out, const at::Tensor &workspace,
             int64_t group, int64_t rows, int64_t columns, int64_t pack, bool macro) {
              native_jit::PrepareOnlyScope prepare;
              gemm(q, weight, scales, weight_scales, out, workspace, group, rows, columns, pack,
                   macro);
          });
    m.def("w8a8_quantize(Tensor x, Tensor(a!) q, Tensor(b!) scales, int group_size) -> ()",
          &quantize);
    m.def("w8a8(Tensor q, Tensor weight, Tensor scales, Tensor weight_scales, Tensor(a!) out, "
          "Tensor(b!) workspace, int group_size, int bm, int bn, int pack, bool macro) -> ()",
          &gemm);
}
} // namespace native_host
