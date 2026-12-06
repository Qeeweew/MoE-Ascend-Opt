"""Stream SGLang's compressed G32 panels directly to its 1C2V INT8 Cube GEMMs.

Supports:
  - Arbitrary H % 256 == 0 and I >= 256 with I % 64 == 0 (e.g. I=512, 640, 2304),
    setting ``interleaved = (I % 256 == 0)`` cleanly.
  - Both clipped SwiGLU (``limit > 0``, e.g. DeepSeek V4.1 limit=10.0) and
    unclipped SwiGLU (``limit == 0``, e.g. Qwen4).
  - Direct execution from either Streaming Prefill ring slots OR already-resident
    ``UnifiedG32ExpertPool`` cache panels (zero-PCIe resident skip).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .expert_cache import g32_packed_layout
from .native import load_library as load_offload_library

from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import (
    NativeOperator,
    load_library as load_dsv41_library,
)

# Effective clamp bound passed to fused dsv41::swiglu_h32_quant when SwiGLU is
# unclipped (limit == 0.0). BF16 finite inputs stay far below 1e20 while keeping
# FP32 exp/div completely NaN-free.
_UNCLIPPED_SWIGLU_LIMIT = 3.4e38


def h32_padded_width(width: int) -> int:
    return ((int(width) + 255) // 256) * 256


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
    dsv41_lib=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (clipped or unclipped) SwiGLU + H32 INT8 quantization into caller buffers.

    Handles both:
      - ``interleaved=True`` (``I % 256 == 0``, e.g. I=512, 2304): uses fused
        ``dsv41::swiglu_h32_quant`` directly in FP32 UB (zero BF16 round-trip),
        with ``_UNCLIPPED_SWIGLU_LIMIT`` when ``limit == 0.0``.
      - ``interleaved=False`` (``I % 64 == 0`` and ``I % 256 != 0``, e.g. I=640):
        computes SwiGLU into a zero-padded 256-aligned buffer and runs native
        ``dsv41::h32_quant(..., interleaved=False)``, which is bit-exact because
        non-interleaved H32 is block-diagonal on 32-element blocks and zero
        padding does not change per-row absmax scales.
    """
    lib = load_dsv41_library() if dsv41_lib is None else dsv41_lib
    rows, two_i = gate_up.shape
    width = two_i // 2
    if rows == 0:
        return out_codes, out_scales

    if 64 <= width <= 5120 and width % 64 == 0 and gate_up.dtype in (torch.bfloat16, torch.float16):
        eff_limit = float(limit) if limit > 0.0 else _UNCLIPPED_SWIGLU_LIMIT
        if interleaved:
            lib.swiglu_h32_quant(gate_up, out_codes, out_scales, eff_limit, count)
            return out_codes, out_scales
        try:
            lib.swiglu_h32_quant(gate_up, out_codes, out_scales, eff_limit, count, False)
            return out_codes, out_scales
        except (TypeError, RuntimeError):
            pass

    gate, up = gate_up.chunk(2, dim=-1)
    if limit > 0.0:
        gate_f = gate.float().clamp(max=float(limit))
        up_f = up.float().clamp(-float(limit), float(limit))
    else:
        gate_f = gate.float()
        up_f = up.float()
    mid = (F.silu(gate_f) * up_f).to(gate_up.dtype)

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
    def __init__(self, layout, hidden, intermediate, *, device, limit, library_dir=None):
        super().__init__(device)
        self.h, self.i = int(hidden), int(intermediate)
        self.limit = float(limit)
        if not math.isfinite(self.limit) or self.limit < 0.0:
            raise ValueError(f"G32 SwiGLU limit must be finite >= 0, got {limit}")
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
        scratch = self.dsv41.int4_g32_a8_scratch
        self.scratch_bytes = max(
            int(scratch(self.h, 2 * self.i, self.device.index)),
            int(scratch(self.i, self.h, self.device.index)),
        )

    def allocate(self, slots, tile_rows):
        library = self.dsv41
        library.precompile_h32_quant(self.h, True, False)
        if self.interleaved and 256 <= self.i <= 5120:
            library.precompile_swiglu_h32_quant(self.i, True)
        elif self.interleaved:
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
        return _ExpertTiles(self, slots, tile_rows)


class _ExpertTiles:
    def __init__(self, ops: G32PrefillOps, slots, tile: int):
        self.ops = ops
        self.tile = int(tile)
        self.panels = []
        for slot in slots:
            wc, wf, wu, dc, df, du = slot.split(ops.layout)
            self.panels.append(
                (
                    wc[None],
                    wf[None],
                    wu.view(torch.float32)[None],
                    dc[None],
                    df[None],
                    du.view(torch.float32)[None],
                )
            )
        # Each tile is a compact grouped_metadata routing plan containing 1 expert (slot 0).
        meta = torch.zeros((self.tile + 1, 8), device="cpu", dtype=torch.int32)
        meta[:, 0] = 1
        meta[:, 1] = meta[:, 6] = torch.arange(self.tile + 1, device="cpu", dtype=torch.int32)
        meta[:, 3] = 1  # grouped_metadata::kVersion = 1
        self.meta = meta.to(ops.device)
        self.gu = torch.empty((self.tile, 2 * ops.i), device=ops.device, dtype=torch.bfloat16)
        self.y = self.gu.new_empty((self.tile, ops.h))
        self.scratch = slots[0].new_empty(ops.scratch_bytes)
        self.qx = self.y.new_empty((self.tile, ops.h), dtype=torch.int8)
        self.qmid = self.qx.new_empty((self.tile, ops.i))
        self.smid = self.y.new_empty(self.tile, dtype=torch.float32)
        if ops.interleaved:
            self.mid_pad = None
            self.qmid_pad = None
        else:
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
        tensors = [self.meta, self.gu, self.y, self.scratch, self.qx, self.qmid, self.smid]
        if self.mid_pad is not None:
            tensors.extend((self.mid_pad, self.qmid_pad))
        return sum(t.nbytes for t in tensors)

    def run_panels(self, panels, inputs, order, weights, output, first: int, count: int) -> None:
        """Execute one expert using its 6 packed G32 panels (from ring OR resident NPU cache)."""
        if count <= 0:
            return
        qx, route_scales = inputs
        ops = self.ops
        dsv41 = ops.dsv41
        gather = ops.library.mxfp4_gather
        scatter = ops.library.mxfp4_scatter
        qx_bf16 = qx.view(torch.bfloat16)
        w13_c, w13_f, w13_u, w2_c, w2_f, w2_u = panels
        end = first + count
        for offset in range(first, end, self.tile):
            rows = min(self.tile, end - offset)
            plan = self.meta[rows]
            gathered = self.qx[:rows]
            gather(qx_bf16, order, gathered.view(torch.bfloat16), offset)
            gu_slice = self.gu[:rows]
            dsv41.int4_g32_a8(
                gathered,
                w13_c,
                w13_f,
                w13_u,
                route_scales[offset : offset + rows],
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
            scatter(y_slice, order, weights, output, offset)

    def run(self, slot: int, inputs, order, weights, output, first: int, count: int) -> None:
        self.run_panels(self.panels[slot], inputs, order, weights, output, first, count)
