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
from typing import Sequence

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

# Grouped metadata ABI from SGLang common/grouped_metadata.h:
#   Header: [active_count, total_rows, status, version=1]
#   Entry:  [expert_or_slot_id, begin_row, row_count, reserved=0]
_META_WORDS = 4
_META_VERSION = 1
_META_ALIGN_WORDS = 8  # 32-byte pointer alignment required by dsv41::int4_g32_a8
_META_RING_SLOTS = 8
_META_RING_INIT_WORDS = 16384


def _align_meta_words(words: int) -> int:
    return ((int(words) + _META_ALIGN_WORDS - 1) // _META_ALIGN_WORDS) * _META_ALIGN_WORDS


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
        uses fused ``dsv41::swiglu_h32_quant(..., False)`` when supported, or
        falls back to zero-padded 256-aligned ``dsv41::h32_quant(..., False)``.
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


def build_grouped_tile_plan(
    entries: Sequence[tuple[int, int, int]],
    tile_rows: int,
) -> list[tuple[int, int, list[tuple[int, int, int]]]]:
    """Split contiguous ``(slot_id, packed_offset, count)`` entries into ``<= tile_rows`` tiles.

    Each returned tile is ``(tile_packed_offset, tile_total_rows, tile_meta_entries)``,
    where each metadata entry is ``(slot_id, local_begin_row, row_count)`` with
    ``local_begin_row`` contiguous from ``0`` to ``tile_total_rows``.
    """
    tiles: list[tuple[int, int, list[tuple[int, int, int]]]] = []
    cur_start = 0
    cur_rows = 0
    cur_entries: list[tuple[int, int, int]] = []

    for slot_id, packed_first, count in entries:
        if count <= 0:
            continue
        rem = count
        pos = packed_first
        while rem > 0:
            if cur_rows == 0:
                cur_start = pos
            space = tile_rows - cur_rows
            take = rem if rem <= space else space
            cur_entries.append((slot_id, cur_rows, take))
            cur_rows += take
            pos += take
            rem -= take
            if cur_rows == tile_rows:
                tiles.append((cur_start, cur_rows, cur_entries))
                cur_rows = 0
                cur_entries = []

    if cur_rows > 0:
        tiles.append((cur_start, cur_rows, cur_entries))
    return tiles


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
        return _ExpertTiles(self, slots, tile_rows, group_size=group_size)


class _ExpertTiles:
    def __init__(self, ops: G32PrefillOps, slots, tile: int, *, group_size: int = 1):
        self.ops = ops
        self.tile = int(tile)
        self.group_size = max(1, int(group_size))
        self.slots = slots
        self.group_meta_stride = _align_meta_words(_META_WORDS * (1 + self.group_size))

        # Single-expert zero-copy (1, ...) panel views for the first expert of each ring slot.
        self.panels = []
        for slot in slots:
            wc, wf, wu, dc, df, du = slot[: ops.bytes].split(ops.layout)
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

        # For group_size > 1, maintain pre-sliced AoS->SoA copy pairs and one reusable SoA buffer.
        if self.group_size > 1:
            group_bytes = self.group_size * ops.bytes
            self.slot_aos = [slot[:group_bytes].view(self.group_size, ops.bytes) for slot in slots]
            self.soa_bytes = [
                torch.empty((self.group_size, sz), device=ops.device, dtype=torch.uint8)
                for sz in ops.layout
            ]
            self.soa_panels = (
                self.soa_bytes[0],
                self.soa_bytes[1],
                self.soa_bytes[2].view(torch.float32),
                self.soa_bytes[3],
                self.soa_bytes[4],
                self.soa_bytes[5].view(torch.float32),
            )
            self.soa_panel_slices = [
                None,
                *(tuple(w[:g] for w in self.soa_panels) for g in range(1, self.group_size + 1)),
            ]
            # Pre-sliced zero-overhead (dst, src) view pairs: unpack_pairs[slot][g]
            self.unpack_pairs = []
            for aos in self.slot_aos:
                per_g = [None]
                for g in range(1, self.group_size + 1):
                    per_g.append(
                        tuple(
                            (dst[:g], aos[:g, seg_start:seg_end])
                            for dst, (seg_start, seg_end) in zip(
                                self.soa_bytes, ops.segment_offsets
                            )
                        )
                    )
                self.unpack_pairs.append(per_g)
        else:
            self.slot_aos = None
            self.soa_bytes = None
            self.soa_panels = None
            self.soa_panel_slices = None
            self.unpack_pairs = None

        # Fast prebuilt metadata table for single-expert slot-0 tiles (zero H2D metadata traffic).
        meta = torch.zeros((self.tile + 1, 8), device="cpu", dtype=torch.int32)
        meta[:, 0] = 1
        meta[:, 1] = meta[:, 6] = torch.arange(self.tile + 1, device="cpu", dtype=torch.int32)
        meta[:, 3] = _META_VERSION
        self.meta = meta.to(ops.device)

        # Rotating pinned host/device metadata ring for ONE-SHOT per-layer metadata upload.
        self._meta_ring_host = [
            torch.empty(_META_RING_INIT_WORDS, dtype=torch.int32, pin_memory=True)
            for _ in range(_META_RING_SLOTS)
        ]
        self._meta_ring_dev = [
            torch.empty(_META_RING_INIT_WORDS, dtype=torch.int32, device=ops.device)
            for _ in range(_META_RING_SLOTS)
        ]
        self._meta_ring_copied = [torch.npu.Event() for _ in range(_META_RING_SLOTS)]
        self._meta_ring_used = [False] * _META_RING_SLOTS
        self._meta_ring_cursor = 0
        # Active device metadata buffer for resident cache pool (capacity up to 65536).
        init_meta_cap = max(self.group_meta_stride, _META_WORDS * 513)
        self._batch_meta_dev = torch.zeros(init_meta_cap, dtype=torch.int32, device=ops.device)

        self.gu = torch.empty((self.tile, 2 * ops.i), device=ops.device, dtype=torch.bfloat16)
        self.y = self.gu.new_empty((self.tile, ops.h))
        self.scratch = slots[0].new_empty(ops.scratch_bytes)
        self.qx = self.y.new_empty((self.tile, ops.h), dtype=torch.int8)
        self.qmid = self.qx.new_empty((self.tile, ops.i))
        self.smid = self.y.new_empty(self.tile, dtype=torch.float32)

        # Probe fused non-interleaved swiglu_h32_quant once; only allocate padding scratch
        # if fallback is actually required on this runtime/geometry.
        self.mid_pad = None
        self.qmid_pad = None
        if not ops.interleaved:
            fused_non_interleaved = False
            if 64 <= ops.i <= 5120 and ops.i % 64 == 0:
                try:
                    eff_limit = ops.limit if ops.limit > 0.0 else _UNCLIPPED_SWIGLU_LIMIT
                    ops.dsv41.swiglu_h32_quant(
                        self.gu[:1], self.qmid[:1], self.smid[:1], eff_limit, None, False
                    )
                    fused_non_interleaved = True
                except (TypeError, RuntimeError):
                    fused_non_interleaved = False
            if not fused_non_interleaved:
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
        tensors = [
            self.meta,
            self._batch_meta_dev,
            *self._meta_ring_dev,
            self.gu,
            self.y,
            self.scratch,
            self.qx,
            self.qmid,
            self.smid,
        ]
        if self.soa_bytes is not None:
            tensors.extend(self.soa_bytes)
        if self.mid_pad is not None:
            tensors.extend((self.mid_pad, self.qmid_pad))
        return sum(t.nbytes for t in tensors)

    def _ensure_batch_meta_capacity(self, num_weight_experts: int) -> None:
        required = _META_WORDS * (1 + int(num_weight_experts))
        if required > self._batch_meta_dev.numel():
            self._batch_meta_dev = torch.zeros(
                required, dtype=torch.int32, device=self.ops.device
            )

    def _upload_flat_metadata(self, flat: list[int], stream: torch.npu.Stream) -> torch.Tensor:
        total_words = len(flat)
        mslot = self._meta_ring_cursor % _META_RING_SLOTS
        self._meta_ring_cursor += 1
        if self._meta_ring_used[mslot]:
            self._meta_ring_copied[mslot].synchronize()

        if total_words > self._meta_ring_host[mslot].numel():
            new_cap = max(total_words, self._meta_ring_host[mslot].numel() * 2)
            self._meta_ring_host[mslot] = torch.empty(new_cap, dtype=torch.int32, pin_memory=True)
            self._meta_ring_dev[mslot] = torch.empty(
                new_cap, dtype=torch.int32, device=self.ops.device
            )

        host_buf = self._meta_ring_host[mslot][:total_words]
        host_buf.copy_(torch.tensor(flat, dtype=torch.int32))
        dev_buf = self._meta_ring_dev[mslot]
        dev_buf[:total_words].copy_(host_buf, non_blocking=True)
        self._meta_ring_copied[mslot].record(stream)
        self._meta_ring_used[mslot] = True
        return dev_buf

    def prepare_layer_metadata(
        self,
        res_tile_plan: list[tuple[int, int, list[tuple[int, int, int]]]],
        group_tile_plans: list[tuple[int, list[tuple[int, int, list[tuple[int, int, int]]]]]],
        stream: torch.npu.Stream,
    ) -> tuple[
        torch.Tensor | None,
        list[tuple[int, int]],
        list[list[torch.Tensor | None]],
    ]:
        """Upload ALL resident + streamed grouped_metadata for the layer in ONE async H2D copy.

        Returns:
          - ``dev_buf``: device staging tensor holding the layer's metadata
          - ``res_slices``: ``(offset, length)`` per resident tile inside ``dev_buf``
          - ``group_meta_views``: per super-slot list of ready-to-pass 32B-aligned
            1D device tensors (or ``None`` when the tile uses ``self.meta[rows]``).
        """
        flat: list[int] = []
        res_slices: list[tuple[int, int]] = []
        for _offset, total_rows, tile_entries in res_tile_plan:
            start = len(flat)
            flat.extend((len(tile_entries), total_rows, 0, _META_VERSION))
            for slot_id, local_begin, row_count in tile_entries:
                flat.extend((slot_id, local_begin, row_count, 0))
            res_slices.append((start, len(flat) - start))

        # Align the start of direct-sliced super-slot tiles to 8 int32s (32 bytes)
        if flat and (len(flat) % _META_ALIGN_WORDS):
            flat.extend([0] * (_META_ALIGN_WORDS - (len(flat) % _META_ALIGN_WORDS)))

        group_meta_spans: list[list[tuple[int, int] | None]] = []
        for g_count, tile_plan in group_tile_plans:
            spans: list[tuple[int, int] | None] = []
            if g_count == 1:
                spans.extend(None for _ in tile_plan)
            else:
                req = _align_meta_words(_META_WORDS * (1 + g_count))
                for _offset, total_rows, tile_entries in tile_plan:
                    start = len(flat)
                    flat.extend((len(tile_entries), total_rows, 0, _META_VERSION))
                    for slot_id, local_begin, row_count in tile_entries:
                        flat.extend((slot_id, local_begin, row_count, 0))
                    used = len(flat) - start
                    if used < req:
                        flat.extend([0] * (req - used))
                    spans.append((start, req))
            group_meta_spans.append(spans)

        if not flat:
            return None, res_slices, [[None for _ in spans] for spans in group_meta_spans]

        dev_buf = self._upload_flat_metadata(flat, stream)
        group_meta_views: list[list[torch.Tensor | None]] = []
        for spans in group_meta_spans:
            views: list[torch.Tensor | None] = []
            for span in spans:
                if span is None:
                    views.append(None)
                else:
                    s, length = span
                    views.append(dev_buf[s : s + length])
            group_meta_views.append(views)
        return dev_buf, res_slices, group_meta_views

    def unpack_super_slot(self, slot: int, group_count: int) -> tuple[torch.Tensor, ...]:
        """Unpack ``group_count`` flat AoS experts from ring ``slot`` into contiguous SoA panels."""
        if group_count == 1:
            return self.panels[slot]
        for dst, src in self.unpack_pairs[slot][group_count]:
            dst.copy_(src)
        return self.soa_panel_slices[group_count]

    def _run_tile(
        self,
        w13_c,
        w13_f,
        w13_u,
        w2_c,
        w2_f,
        w2_u,
        plan: torch.Tensor,
        offset: int,
        rows: int,
        single_expert: bool,
        qx_bf16: torch.Tensor,
        packed_order: torch.Tensor,
        packed_tokens: torch.Tensor | None,
        packed_scales: torch.Tensor,
        packed_weights: torch.Tensor | None,
        weights: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        ops = self.ops
        dsv41 = ops.dsv41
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
        if single_expert:
            ops.library.mxfp4_scatter(y_slice, packed_order, weights, output, offset)
        else:
            # BF16 * FP32 promotes to FP32 in a single fused aclnnMul kernel.
            weighted = y_slice * packed_weights[offset : offset + rows].unsqueeze(1)
            output.index_add_(0, packed_tokens[offset : offset + rows], weighted)

    def run_resident_plan(
        self,
        panels: tuple[torch.Tensor, ...],
        tile_plan: list[tuple[int, int, list[tuple[int, int, int]]]],
        dev_meta_buf: torch.Tensor | None,
        meta_slices: list[tuple[int, int]],
        qx: torch.Tensor,
        packed_order: torch.Tensor,
        packed_tokens: torch.Tensor | None,
        packed_scales: torch.Tensor,
        packed_weights: torch.Tensor | None,
        weights: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        if not tile_plan:
            return
        w13_c, w13_f, w13_u, w2_c, w2_f, w2_u = panels
        self._ensure_batch_meta_capacity(int(w13_c.shape[0]))
        batch_meta = self._batch_meta_dev
        qx_bf16 = qx.view(torch.bfloat16)
        for (offset, rows, tile_entries), (meta_off, meta_len) in zip(tile_plan, meta_slices):
            batch_meta[:meta_len].copy_(dev_meta_buf[meta_off : meta_off + meta_len])
            self._run_tile(
                w13_c,
                w13_f,
                w13_u,
                w2_c,
                w2_f,
                w2_u,
                batch_meta,
                offset,
                rows,
                len(tile_entries) == 1,
                qx_bf16,
                packed_order,
                packed_tokens,
                packed_scales,
                packed_weights,
                weights,
                output,
            )

    def run_super_slot_plan(
        self,
        slot: int,
        group_count: int,
        tile_plan: list[tuple[int, int, list[tuple[int, int, int]]]],
        meta_views: list[torch.Tensor | None],
        qx: torch.Tensor,
        packed_order: torch.Tensor,
        packed_tokens: torch.Tensor | None,
        packed_scales: torch.Tensor,
        packed_weights: torch.Tensor | None,
        weights: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        """Unpack a super-slot and run its pre-uploaded grouped GEMM tiles with zero metadata sync."""
        if not tile_plan:
            return
        w13_c, w13_f, w13_u, w2_c, w2_f, w2_u = self.unpack_super_slot(slot, group_count)
        qx_bf16 = qx.view(torch.bfloat16)
        for (offset, rows, tile_entries), meta_view in zip(tile_plan, meta_views):
            plan = self.meta[rows] if meta_view is None else meta_view
            self._run_tile(
                w13_c,
                w13_f,
                w13_u,
                w2_c,
                w2_f,
                w2_u,
                plan,
                offset,
                rows,
                len(tile_entries) == 1,
                qx_bf16,
                packed_order,
                packed_tokens,
                packed_scales,
                packed_weights,
                weights,
                output,
            )

    def run_panels(self, panels, inputs, order, weights, output, first: int, count: int) -> None:
        """Execute one expert using its 6 packed G32 panels (single-expert compatibility path)."""
        if count <= 0:
            return
        qx, route_scales = inputs
        w13_c, w13_f, w13_u, w2_c, w2_f, w2_u = panels
        qx_bf16 = qx.view(torch.bfloat16)
        end = first + count
        for offset in range(first, end, self.tile):
            rows = min(self.tile, end - offset)
            self._run_tile(
                w13_c,
                w13_f,
                w13_u,
                w2_c,
                w2_f,
                w2_u,
                self.meta[rows],
                offset,
                rows,
                True,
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
