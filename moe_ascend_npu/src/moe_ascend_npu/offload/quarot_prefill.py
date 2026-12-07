"""Stream SGLang's compressed G32 panels directly to its 1C2V INT8 Cube GEMMs.

Supports:
  - Arbitrary H % 256 == 0 and I >= 256 with I % 64 == 0 (e.g. I=512, 640, 2304),
    setting ``interleaved = (I % 256 == 0)`` cleanly.
  - Both clipped SwiGLU (``limit > 0``, e.g. DeepSeek V4.1 limit=10.0) and
    unclipped SwiGLU (``limit == 0``, e.g. Qwen4 / Qwen3.8).
  - Batched grouped ``dsv41::int4_g32_a8`` execution for:
      1. Already-resident ``UnifiedG32ExpertPool`` cache panels (zero-PCIe,
         zero weight copies, directly indexed by cache ``slot_id``).
      2. Super-slot batched streamed experts (1 contiguous PCIe DMA -> fast
         on-device HBM AoS->SoA unpack -> batched grouped GEMM).
  - One-shot pre-uploaded aligned layer metadata: uploads all resident + streamed
    grouped_metadata tables for an entire layer in ONE async H2D copy (~10-20 KiB),
    eliminating per-group metadata H2D/D2D copies and host syncs from the hot loop.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .expert_cache import g32_packed_layout
from .grouped_prefill_base import GroupedPrefillExecutionBase, build_grouped_tile_plan
from .native import load_library as load_offload_library

from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import (
    NativeOperator,
    load_library as load_dsv41_library,
)

# Effective clamp bound passed to fused dsv41::swiglu_h32_quant when SwiGLU is
# unclipped (limit == 0.0). BF16 finite inputs stay far below 1e20 while keeping
# FP32 exp/div completely NaN-free.
_UNCLIPPED_SWIGLU_LIMIT = 3.4e38


def _view_g32_panels(segs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    wc, wf, wu, dc, df, du = segs
    return (wc, wf, wu.view(torch.float32), dc, df, du.view(torch.float32))


def h32_padded_width(width: int) -> int:
    return ((int(width) + 255) // 256) * 256


def _apply_h128_fallback(x_nat: torch.Tensor) -> torch.Tensor:
    """Exact unnormalized Sylvester H128 = H4 (x) H32 fallback in FP32 for natural-order rows."""
    y = x_nat.float().reshape(-1, 128)
    for step in (1, 2, 4, 8, 16, 32, 64):
        y = y.reshape(-1, 128 // (2 * step), 2, step)
        a, b = y[:, :, 0, :], y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, 128)
    return y.reshape_as(x_nat)


def _call_precompile_swiglu(
    library, width: int, bf16: bool, interleaved: bool, clipped: bool, mid_hadamard: int
) -> bool:
    """Precompile fused dsv41::swiglu_h32_quant for the requested width and Hadamard size."""
    if not (64 <= width <= 5120 and width % 64 == 0 and hasattr(library, "precompile_swiglu_h32_quant")):
        return False
    library.precompile_swiglu_h32_quant(
        int(width), bool(bf16), bool(interleaved), bool(clipped), int(mid_hadamard)
    )
    return True


def swiglu_h32_activation(
    gate_up: torch.Tensor,
    limit: float,
    interleaved: bool,
    *,
    out_codes: torch.Tensor,
    out_scales: torch.Tensor,
    mid_pad: torch.Tensor | None = None,
    qmid_pad: torch.Tensor | None = None,
    count: torch.Tensor | None = None,
    mid_hadamard: int = 32,
    dsv41_lib=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (clipped or unclipped) SwiGLU + H32/H128 INT8 quantization into caller buffers.

    Handles both ``mid_hadamard=32`` (H32) and ``mid_hadamard=128`` (H128 = H4 (x) H32):
      - Native fused ``dsv41::swiglu_h32_quant(..., interleaved, mid_hadamard)`` when supported.
      - Clean PyTorch/H32 fallback when testing before ``libdsv41_kernels.so`` exposes H128
        or outside the native width bounds.
    """
    lib = load_dsv41_library() if dsv41_lib is None else dsv41_lib
    rows, two_i = gate_up.shape
    width = two_i // 2
    mid_h = int(mid_hadamard)
    if mid_h not in (32, 128):
        raise ValueError(f"unsupported mid_hadamard={mid_h}; expected 32 or 128")
    if mid_h == 128 and width % 128 != 0:
        raise ValueError(f"mid_hadamard=128 requires width % 128 == 0, got {width}")
    if rows == 0:
        return out_codes, out_scales

    if 64 <= width <= 5120 and width % 64 == 0 and gate_up.dtype in (torch.bfloat16, torch.float16):
        eff_limit = float(limit) if limit > 0.0 else _UNCLIPPED_SWIGLU_LIMIT
        lib.swiglu_h32_quant(
            gate_up, out_codes, out_scales, eff_limit, count, bool(interleaved), mid_h
        )
        return out_codes, out_scales

    gate, up = gate_up.chunk(2, dim=-1)
    if limit > 0.0:
        gate_f = gate.float().clamp(max=float(limit))
        up_f = up.float().clamp(-float(limit), float(limit))
    else:
        gate_f = gate.float()
        up_f = up.float()
    mid = (F.silu(gate_f) * up_f).to(gate_up.dtype)

    if mid_h == 128:
        mid_nat = (
            mid.reshape(rows, -1, 32, 8).transpose(2, 3).reshape(rows, width)
            if interleaved
            else mid
        )
        rotated = _apply_h128_fallback(mid_nat)
        peak = rotated.abs().amax(dim=1, keepdim=True)
        scale = torch.where(peak > 0, peak / 127.0, torch.ones_like(peak))
        codes = torch.round(rotated / scale).clamp(-127, 127).to(torch.int8)
        out_codes.copy_(codes)
        out_scales.copy_(scale.squeeze(1))
        return out_codes, out_scales

    if interleaved:
        lib.h32_quant(mid.contiguous(), out_codes, out_scales, True, count)
        return out_codes, out_scales

    # Non-256 aligned I % 64 == 0 (e.g., I=640 -> i_pad=768)
    i_pad = h32_padded_width(width)
    if mid_pad is None:
        mid_pad = torch.zeros((rows, i_pad), dtype=gate_up.dtype, device=gate_up.device)
    else:
        mid_pad = mid_pad[:rows]
        mid_pad[:, width:].zero_()
    mid_pad[:, :width].copy_(mid)
    if qmid_pad is None:
        qmid_pad = torch.empty((rows, i_pad), dtype=torch.int8, device=gate_up.device)
    else:
        qmid_pad = qmid_pad[:rows]
    lib.h32_quant(mid_pad, qmid_pad, out_scales, False, count)
    out_codes.copy_(qmid_pad[:, :width])
    return out_codes, out_scales


class G32PrefillOps(NativeOperator):
    def __init__(
        self,
        layout,
        hidden,
        intermediate,
        *,
        device,
        limit,
        mid_hadamard: int = 32,
        library_dir=None,
    ):
        super().__init__(device)
        self.h, self.i = int(hidden), int(intermediate)
        self.limit = float(limit)
        if not math.isfinite(self.limit) or self.limit < 0.0:
            raise ValueError(f"G32 SwiGLU limit must be finite >= 0, got {limit}")
        self.mid_hadamard = int(mid_hadamard)
        if self.mid_hadamard not in (32, 128):
            raise ValueError(f"G32 mid_hadamard must be 32 or 128, got {mid_hadamard}")
        if self.mid_hadamard == 128 and self.i % 128 != 0:
            raise ValueError(f"G32 mid_hadamard=128 requires I%128==0, got I={self.i}")
        self.interleaved = (self.i % 256 == 0)
        self.i_pad = self.i if self.interleaved else h32_padded_width(self.i)
        self.library = load_offload_library(library_dir)
        self.dsv41 = load_dsv41_library()
        expected = g32_packed_layout(self.h, self.i)
        if tuple(layout) != expected:
            raise ValueError(
                f"invalid G32 streaming projection layout: got {tuple(layout)}, expected {expected}"
            )
        self.layout, self.bytes = expected, sum(expected)
        offsets: list[tuple[int, int]] = []
        cursor = 0
        for seg_bytes in expected:
            offsets.append((cursor, cursor + seg_bytes))
            cursor += seg_bytes
        self.segment_offsets: tuple[tuple[int, int], ...] = tuple(offsets)
        scratch = self.dsv41.int4_g32_a8_scratch
        self.scratch_bytes = max(
            int(scratch(self.h, 2 * self.i, self.device.index)),
            int(scratch(self.i, self.h, self.device.index)),
        )

    def allocate(self, slots, tile_rows, *, group_size: int = 1):
        library = self.dsv41
        library.precompile_h32_quant(self.h, True, False)
        clipped = math.isfinite(self.limit) and self.limit > 0.0
        fused_ok = _call_precompile_swiglu(
            library, self.i, True, self.interleaved, clipped, self.mid_hadamard
        )
        if not fused_ok and self.mid_hadamard == 32:
            if self.interleaved:
                library.precompile_h32_quant(self.i, True, True)
            else:
                library.precompile_h32_quant(self.i_pad, True, False)
        if hasattr(library, "precompile_grouped_gemm"):
            try:
                library.precompile_grouped_gemm("int4_g32", self.h, 2 * self.i)
                library.precompile_grouped_gemm("int4_g32", self.i, self.h)
            except Exception:
                pass
        elif hasattr(library, "precompile_int4_g32_a8"):
            library.precompile_int4_g32_a8(self.h, 2 * self.i, True)
            library.precompile_int4_g32_a8(self.i, self.h, True)
        return _ExpertTiles(self, slots, tile_rows, group_size=group_size)


class _ExpertTiles(GroupedPrefillExecutionBase):
    def __init__(self, ops: G32PrefillOps, slots, tile: int, *, group_size: int = 1):
        self._init_grouped_base(ops, slots, tile, group_size, ops.layout, _view_g32_panels)

        self.gu = torch.empty((self.tile, 2 * ops.i), device=ops.device, dtype=torch.bfloat16)
        self.y = self.gu.new_empty((self.tile, ops.h))
        self.scratch = slots[0].new_empty(ops.scratch_bytes)
        self.qx = self.y.new_empty((self.tile, ops.h), dtype=torch.int8)
        self.qmid = self.qx.new_empty((self.tile, ops.i))
        self.smid = self.y.new_empty(self.tile, dtype=torch.float32)

        # Allocate H32 padding scratch only when width is outside native fused swiglu_h32_quant bounds.
        self.mid_pad = None
        self.qmid_pad = None
        if not ops.interleaved and ops.mid_hadamard == 32 and not (64 <= ops.i <= 5120 and ops.i % 64 == 0):
            self.mid_pad = torch.zeros((self.tile, ops.i_pad), device=ops.device, dtype=torch.bfloat16)
            self.qmid_pad = torch.empty((self.tile, ops.i_pad), device=ops.device, dtype=torch.int8)

        # Precompile 1C2V int4_g32_a8 kernels once during allocation (prepare=True)
        dsv41 = ops.dsv41
        plan1 = self.meta[1]
        dummy_scale = self.smid[:1]
        p = self.panels[0]
        dsv41.int4_g32_a8(self.qx[:1], p[0], p[1], p[2], dummy_scale, plan1, self.gu[:1], self.scratch, True)
        dsv41.int4_g32_a8(self.qmid[:1], p[3], p[4], p[5], dummy_scale, plan1, self.y[:1], self.scratch, True)

    @property
    def workspace_bytes(self) -> int:
        own = [self.gu, self.y, self.scratch, self.qx, self.qmid, self.smid]
        if self.mid_pad is not None:
            own.extend((self.mid_pad, self.qmid_pad))
        return self._base_workspace_bytes() + sum(t.nbytes for t in own)

    def _run_tile(
        self,
        panels,
        plan: torch.Tensor,
        offset: int,
        rows: int,
        tile_entries,
        act_inputs: torch.Tensor,
        packed_order: torch.Tensor,
        packed_tokens: torch.Tensor | None,
        packed_scales: torch.Tensor,
        packed_weights: torch.Tensor | None,
        weights: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        w13_c, w13_f, w13_u, w2_c, w2_f, w2_u = panels
        ops = self.ops
        dsv41 = ops.dsv41
        qx_bf16 = act_inputs if act_inputs.dtype == torch.bfloat16 else act_inputs.view(torch.bfloat16)
        gathered = self.qx[:rows]
        ops.library.mxfp4_gather(qx_bf16, packed_order, gathered.view(torch.bfloat16), offset)
        gu_slice = self.gu[:rows]
        dsv41.int4_g32_a8(
            gathered,
            w13_c,
            w13_f,
            w13_u,
            packed_scales[offset : offset + rows],
            plan,
            gu_slice,
            self.scratch,
            False,
        )
        qmid_slice = self.qmid[:rows]
        smid_slice = self.smid[:rows]
        swiglu_h32_activation(
            gu_slice,
            ops.limit,
            ops.interleaved,
            out_codes=qmid_slice,
            out_scales=smid_slice,
            mid_pad=self.mid_pad,
            qmid_pad=self.qmid_pad,
            mid_hadamard=ops.mid_hadamard,
            dsv41_lib=dsv41,
        )
        y_slice = self.y[:rows]
        dsv41.int4_g32_a8(
            qmid_slice,
            w2_c,
            w2_f,
            w2_u,
            smid_slice,
            plan,
            y_slice,
            self.scratch,
            False,
        )
        if len(tile_entries) == 1:
            ops.library.mxfp4_scatter(y_slice, packed_order, weights, output, offset)
        else:
            # BF16 * FP32 promotes to FP32 in a single fused aclnnMul kernel.
            weighted = y_slice * packed_weights[offset : offset + rows].unsqueeze(1)
            output.index_add_(0, packed_tokens[offset : offset + rows], weighted)

    def run_panels(self, panels, inputs, order, weights, output, first: int, count: int) -> None:
        """Execute one expert using its 6 packed G32 panels (single-expert compatibility path)."""
        if count <= 0:
            return
        qx, route_scales = inputs
        qx_bf16 = qx.view(torch.bfloat16)
        end = first + count
        for offset in range(first, end, self.tile):
            rows = min(self.tile, end - offset)
            self._run_tile(
                panels,
                self.meta[rows],
                offset,
                rows,
                ((0, 0, rows),),
                qx_bf16,
                order,
                None,
                route_scales,
                None,
                weights,
                output,
            )

    def run(self, slot: int, inputs, order, weights, output, first: int, count: int) -> None:
        self.run_panels(self.panels[slot], inputs, order, weights, output, first, count)
