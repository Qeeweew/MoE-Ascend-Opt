"""Graph-safe dual-path G32 MoE executor (NPU cached hits + async CPU misses).

Execution sequence per layer in Decode / Verify:
  1. ``g32_cache_route_split`` -> ``hit_meta, hit_order, hit_route_idx, miss_ids, histogram``
  2. Launch async CPU ``QuaRotG32MoE`` callback on ``miss_ids`` (non-blocking, overlaps NPU)
  3. Concurrently on NPU:
       - ``h32_quant(x, False)`` (skipped if caller shares codes with NPU shared expert)
       - ``g32_cache_gather_qint8``
       - SGLang 1C2V ``dsv41::int4_g32_a8`` (gate+up ``w13``)
       - ``swiglu_h32`` (clipped or unclipped; interleaved for I%256==0, padded for I%64==0)
       - SGLang 1C2V ``dsv41::int4_g32_a8`` (down ``w2``)
       - ``g32_cache_weighted_combine`` -> ``hit_out``
       - Optional NPU shared expert (inline or on auxiliary NPU stream)
  4. Join CPU callback -> ``output = hit_out + cpu_out`` (+ ``shared_out`` if provided).

Kernel dispatch (aligned 100% with Subagent 2's ``feat/thesis-g32-cache-kernels``):
  - Native path when ``torch.ops.moe_offload`` provides:
      1. ``g32_cache_route_split(topk_ids, slot_table, valid_tokens_buf, hit_meta, hit_order, hit_route_idx, miss_ids, histogram, capacity, track)``
      2. ``g32_cache_gather_qint8(qx, scales, hit_order, hit_meta, out_qx, out_scales)``
      3. ``g32_cache_weighted_combine(hit_y, topk_weights, hit_order, hit_route_idx, hit_meta, out_hit)``
      4. ``precompile_g32_cache(device=-1, include_fp32_out=True, include_bf16_out=True)``
  - Fallback path (100% NPU-Graph-safe, zero host sync):
      Built on ``dsv41::route_bucket``, ``dsv41::route_gather_a8``, and ``dsv41::route_combine``
      so standalone runtime tests run directly on NPU without requiring native cache kernels.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from typing import Callable

import torch
import torch_npu  # noqa: F401

from moe_ascend_npu.offload.bridge import CPUBridge
from moe_ascend_npu.offload.expert_cache import UnifiedG32ExpertPool
from moe_ascend_npu.offload.quarot_prefill import (
    h32_padded_width,
    swiglu_h32_activation,
)
from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import (
    load_library as load_dsv41_library,
)

logger = logging.getLogger(__name__)


def _try_load_offload_ops():
    try:
        from moe_ascend_npu.offload.native import load_library as load_offload_library

        return load_offload_library()
    except Exception:
        return None


def _has_native_cache_ops(offload_ops) -> bool:
    if offload_ops is None:
        return False
    return all(
        hasattr(offload_ops, name)
        for name in (
            "g32_cache_route_split",
            "g32_cache_gather_qint8",
            "g32_cache_weighted_combine",
        )
    )


class G32CacheKernelOps:
    """Adapter over Subagent 2's native cache ops with a Graph-safe Ascend C fallback."""

    def __init__(self, *, device: torch.device, backend: str = "auto"):
        if backend not in ("auto", "native", "fallback"):
            raise ValueError(f"invalid cache kernel backend: {backend!r}")
        self.device = device
        self.dsv41 = load_dsv41_library()
        self.offload = _try_load_offload_ops()
        native_ready = _has_native_cache_ops(self.offload)
        if backend == "native" and not native_ready:
            raise RuntimeError(
                "native g32_cache_{route_split,gather_qint8,weighted_combine} ops are not loaded"
            )
        self.use_native = (backend == "native") or (backend == "auto" and native_ready)
        self.cores = (
            int(torch.ops.dsv41.core_count(device.index))
            if hasattr(torch.ops.dsv41, "core_count")
            else 48
        )
        self._native_precompiled = False

    def precompile(self) -> None:
        if self.use_native and not self._native_precompiled:
            if hasattr(self.offload, "precompile_g32_cache"):
                self.offload.precompile_g32_cache(self.device.index, True, True)
            self._native_precompiled = True

    def route_split(
        self,
        topk_ids: torch.Tensor,
        slot_table: torch.Tensor,
        valid_tokens_buf: torch.Tensor | None,
        hit_meta: torch.Tensor,
        hit_order: torch.Tensor,
        hit_route_idx: torch.Tensor,
        miss_ids: torch.Tensor,
        histogram: torch.Tensor | None,
        *,
        capacity: int,
        track: bool,
        scratch_ctx: "_HybridContext",
    ) -> None:
        """Split ``topk_ids [M, K]`` into NPU hit metadata + CPU ``miss_ids`` and update ``histogram``."""
        if self.use_native:
            self.offload.g32_cache_route_split(
                topk_ids,
                slot_table,
                valid_tokens_buf,
                hit_meta,
                hit_order,
                hit_route_idx,
                miss_ids,
                histogram if track else None,
                int(capacity),
                bool(track),
            )
            return

        # Graph-safe Ascend C fallback: O(E) bucketing + vectorized slot remap (zero host sync!)
        num_experts = slot_table.numel()
        valid_mask = (topk_ids >= 0) & (topk_ids < num_experts)
        if valid_tokens_buf is not None:
            row_valid = scratch_ctx.row_idx < valid_tokens_buf[0]
            valid_mask = valid_mask & row_valid[:, None]
        safe_ids = torch.where(valid_mask, topk_ids, scratch_ctx.zero_i32)
        looked_up = slot_table.index_select(0, safe_ids.reshape(-1)).reshape_as(topk_ids)
        hit_mask = valid_mask & (looked_up >= 0)

        # Write miss_ids in-place (preserves fixed Graph address for CPUBridge!)
        miss_vals = torch.where(valid_mask & (~hit_mask), topk_ids, scratch_ctx.neg1_i32)
        miss_ids.copy_(miss_vals)

        if track and histogram is not None:
            valid_i64 = valid_mask.reshape(-1).to(torch.int64)
            histogram[:num_experts].scatter_add_(0, safe_ids.reshape(-1).to(torch.int64), valid_i64)
            histogram[num_experts : num_experts + 1].add_(valid_i64.sum().reshape(1))
            histogram[num_experts + 1 : num_experts + 2].add_(
                hit_mask.reshape(-1).to(torch.int64).sum().reshape(1)
            )

        hit_local = torch.where(hit_mask, topk_ids, scratch_ctx.neg1_i32)
        self.dsv41.route_bucket(
            hit_local,
            scratch_ctx.out_hit_ids,
            scratch_ctx.counts,
            scratch_ctx.offsets,
            hit_order,
            scratch_ctx.meta_local,
            scratch_ctx.bucket_ws,
            0,
        )
        span = 4 * (num_experts + 1)
        hit_meta[:span].copy_(scratch_ctx.meta_local)
        entries = hit_meta[4:span].view(num_experts, 4)
        active_entries = scratch_ctx.entry_idx < hit_meta[0]
        mapped_slots = slot_table.index_select(0, entries[:, 0].clamp(0, num_experts - 1))
        entries[:, 0].copy_(torch.where(active_entries, mapped_slots, scratch_ctx.zero_i32))

    def gather_qint8(
        self,
        qx: torch.Tensor,
        scales: torch.Tensor,
        hit_order: torch.Tensor,
        hit_meta: torch.Tensor,
        out_qx: torch.Tensor,
        out_scales: torch.Tensor,
        *,
        inverse: torch.Tensor,
        topk: int,
    ) -> None:
        if self.use_native:
            self.offload.g32_cache_gather_qint8(
                qx,
                scales,
                hit_order,
                hit_meta,
                out_qx,
                out_scales,
            )
            return

        self.dsv41.route_gather_a8(
            qx,
            hit_order,
            hit_meta,
            out_qx,
            inverse,
            int(topk),
            scales,
            out_scales,
        )

    def weighted_combine(
        self,
        hit_y: torch.Tensor,
        topk_weights: torch.Tensor,
        hit_order: torch.Tensor,
        hit_route_idx: torch.Tensor,
        hit_meta: torch.Tensor,
        out_hit: torch.Tensor,
        *,
        out_hit_ids: torch.Tensor,
        inverse: torch.Tensor,
    ) -> None:
        if self.use_native:
            self.offload.g32_cache_weighted_combine(
                hit_y,
                topk_weights,
                hit_order,
                hit_route_idx,
                hit_meta,
                out_hit,
            )
            return

        self.dsv41.route_combine(hit_y, inverse, out_hit_ids, topk_weights, out_hit)


@dataclass
class _HybridContext:
    rows: int
    topk: int
    dtype: torch.dtype
    hit_meta: torch.Tensor
    meta_local: torch.Tensor
    hit_order: torch.Tensor
    hit_route_idx: torch.Tensor
    out_hit_ids: torch.Tensor
    miss_ids: torch.Tensor
    counts: torch.Tensor
    offsets: torch.Tensor
    bucket_ws: torch.Tensor
    qx: torch.Tensor
    scales: torch.Tensor
    sorted_qx: torch.Tensor
    sorted_scales: torch.Tensor
    inverse: torch.Tensor
    gate_up: torch.Tensor
    qmid: torch.Tensor
    smid: torch.Tensor
    values: torch.Tensor
    hit_out: torch.Tensor
    scratch: torch.Tensor
    mid_pad: torch.Tensor | None
    qmid_pad: torch.Tensor | None
    zero_i32: torch.Tensor
    neg1_i32: torch.Tensor
    entry_idx: torch.Tensor
    row_idx: torch.Tensor


class HybridG32Executor:
    """Graph-safe dual-path G32 MoE executor for one layer sharing a ``UnifiedG32ExpertPool``."""

    def __init__(
        self,
        pool: UnifiedG32ExpertPool,
        layer_id: int,
        bridge: CPUBridge,
        *,
        limit: float = 10.0,
        backend: str = "auto",
        use_aux_stream: bool | None = None,
    ):
        self.pool = pool
        self.layer_id = int(layer_id)
        self.bridge = bridge
        self.limit = float(limit)
        if not math.isfinite(self.limit) or self.limit < 0.0:
            raise ValueError(f"HybridG32Executor limit must be finite >= 0, got {limit}")
        self.device = pool.device
        self.h = pool.h
        self.i = pool.i
        self.interleaved = (self.i % 256 == 0)
        self.i_pad = self.i if self.interleaved else h32_padded_width(self.i)
        self.kernel_ops = G32CacheKernelOps(device=self.device, backend=backend)
        self.dsv41 = self.kernel_ops.dsv41
        self.scratch_bytes = max(
            int(self.dsv41.int4_g32_a8_scratch(self.h, 2 * self.i, self.device.index)),
            int(self.dsv41.int4_g32_a8_scratch(self.i, self.h, self.device.index)),
        )
        if use_aux_stream is None:
            use_aux_stream = os.environ.get("MOE_SHARED_AUX_STREAM", "0") == "1"
        self.use_aux_stream = bool(use_aux_stream)
        self._aux_stream: torch.npu.Stream | None = (
            torch.npu.Stream(device=self.device) if self.use_aux_stream else None
        )
        self._graph_contexts: dict[tuple[int, int, int, torch.dtype], _HybridContext] = {}
        self._eager_contexts: dict[tuple[int, int, torch.dtype], _HybridContext] = {}
        self._warmed_kernels = False

    def _allocate_context(self, rows: int, topk: int, dtype: torch.dtype) -> _HybridContext:
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError(
                f"warm HybridG32Executor for (rows={rows}, topk={topk}) before NPU Graph capture"
            )
        num_experts = self.pool.num_experts
        capacity = self.pool.capacity
        total_routes = rows * topk
        dev = self.device
        # Native route_split expects exact 4*(capacity+1); fallback needs >= 4*(max(E, capacity)+1).
        meta_entries = capacity if self.kernel_ops.use_native else max(num_experts, capacity)
        hit_meta = torch.zeros(4 * (meta_entries + 1), dtype=torch.int32, device=dev)
        hit_meta[3] = 1
        meta_local = torch.zeros(4 * (num_experts + 1), dtype=torch.int32, device=dev)
        meta_local[3] = 1
        ctx = _HybridContext(
            rows=rows,
            topk=topk,
            dtype=dtype,
            hit_meta=hit_meta,
            meta_local=meta_local,
            hit_order=torch.empty(total_routes, dtype=torch.int32, device=dev),
            hit_route_idx=torch.empty(total_routes, dtype=torch.int32, device=dev),
            out_hit_ids=torch.empty((rows, topk), dtype=torch.int32, device=dev),
            miss_ids=torch.empty((rows, topk), dtype=torch.int32, device=dev),
            counts=torch.empty(num_experts, dtype=torch.int32, device=dev),
            offsets=torch.empty(num_experts + 1, dtype=torch.int32, device=dev),
            bucket_ws=torch.empty(
                (min(self.kernel_ops.cores, num_experts), (num_experts + 15) // 16 * 16),
                dtype=torch.int32,
                device=dev,
            ),
            qx=torch.empty((rows, self.h), dtype=torch.int8, device=dev),
            scales=torch.empty(rows, dtype=torch.float32, device=dev),
            sorted_qx=torch.empty((total_routes, self.h), dtype=torch.int8, device=dev),
            sorted_scales=torch.empty(total_routes, dtype=torch.float32, device=dev),
            inverse=torch.empty(total_routes, dtype=torch.int32, device=dev),
            gate_up=torch.empty((total_routes, 2 * self.i), dtype=torch.bfloat16, device=dev),
            qmid=torch.empty((total_routes, self.i), dtype=torch.int8, device=dev),
            smid=torch.empty(total_routes, dtype=torch.float32, device=dev),
            values=torch.empty((total_routes, self.h), dtype=torch.bfloat16, device=dev),
            hit_out=torch.empty((rows, self.h), dtype=torch.bfloat16, device=dev),
            scratch=torch.empty(self.scratch_bytes, dtype=torch.uint8, device=dev),
            mid_pad=(
                None
                if self.interleaved
                else torch.zeros((total_routes, self.i_pad), dtype=torch.bfloat16, device=dev)
            ),
            qmid_pad=(
                None
                if self.interleaved
                else torch.empty((total_routes, self.i_pad), dtype=torch.int8, device=dev)
            ),
            zero_i32=torch.zeros(1, dtype=torch.int32, device=dev),
            neg1_i32=torch.full((1,), -1, dtype=torch.int32, device=dev),
            entry_idx=torch.arange(num_experts, dtype=torch.int32, device=dev),
            row_idx=torch.arange(rows, dtype=torch.int32, device=dev),
        )
        self._warm_kernels(ctx)
        return ctx

    def _warm_kernels(self, ctx: _HybridContext) -> None:
        if self._warmed_kernels:
            return
        self.kernel_ops.precompile()
        self.dsv41.precompile_h32_quant(self.h, True, False)
        if self.interleaved and 256 <= self.i <= 5120:
            self.dsv41.precompile_swiglu_h32_quant(self.i, True)
        elif self.interleaved:
            self.dsv41.precompile_h32_quant(self.i, True, True)
        else:
            self.dsv41.precompile_h32_quant(self.i_pad, True, False)
        if hasattr(self.dsv41, "precompile_grouped_gemm"):
            try:
                self.dsv41.precompile_grouped_gemm("int4_g32", self.h, 2 * self.i)
                self.dsv41.precompile_grouped_gemm("int4_g32", self.i, self.h)
            except Exception:
                pass
        if ctx.rows > 0:
            self.dsv41.int4_g32_a8(
                ctx.sorted_qx,
                *self.pool.gate_up_weights,
                ctx.sorted_scales,
                ctx.hit_meta,
                ctx.gate_up,
                ctx.scratch,
                True,
            )
            self.dsv41.int4_g32_a8(
                ctx.qmid,
                *self.pool.down_weights,
                ctx.smid,
                ctx.hit_meta,
                ctx.values,
                ctx.scratch,
                True,
            )
        self._warmed_kernels = True

    def prepare(self, rows: int, topk: int, dtype: torch.dtype = torch.bfloat16) -> _HybridContext:
        """Preallocate fixed-address Graph buffers and JIT kernels before capture."""
        stream_id = int(torch.npu.current_stream(self.device).npu_stream)
        key = (stream_id, int(rows), int(topk), dtype)
        ctx = self._graph_contexts.get(key)
        if ctx is None:
            ctx = self._allocate_context(int(rows), int(topk), dtype)
            self._graph_contexts[key] = ctx
        return ctx

    def _get_context(self, rows: int, topk: int, dtype: torch.dtype) -> _HybridContext:
        stream_id = int(torch.npu.current_stream(self.device).npu_stream)
        capturing = torch.npu.is_current_stream_capturing()
        gkey = (stream_id, rows, topk, dtype)
        ctx = self._graph_contexts.get(gkey)
        if ctx is not None:
            return ctx
        if capturing:
            ekey = (stream_id, topk, dtype)
            ectx = self._eager_contexts.get(ekey)
            if ectx is not None and ectx.rows == rows:
                self._graph_contexts[gkey] = ectx
                del self._eager_contexts[ekey]
                return ectx
            raise RuntimeError(
                f"HybridG32Executor shape (rows={rows}, topk={topk}) not prepared before NPU Graph capture"
            )
        ekey = (stream_id, topk, dtype)
        ectx = self._eager_contexts.get(ekey)
        if ectx is not None and ectx.rows == rows:
            return ectx
        ctx = self._allocate_context(rows, topk, dtype)
        self._eager_contexts[ekey] = ctx
        return ctx

    def forward(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        *,
        valid_tokens: torch.Tensor | None = None,
        quantized_input: tuple[torch.Tensor, torch.Tensor] | None = None,
        shared_fn: Callable[[torch.Tensor, tuple[torch.Tensor, torch.Tensor]], torch.Tensor] | None = None,
        track: bool = True,
        return_separate_shared: bool = False,
    ):
        """Run Graph-safe dual-path hybrid G32 MoE for one layer."""
        rows, hidden = x.shape
        if rows == 0:
            empty = torch.empty_like(x)
            return (empty, None) if return_separate_shared else empty
        if hidden != self.h:
            raise ValueError(f"HybridG32Executor expected hidden={self.h}, got {hidden}")
        topk = ids.shape[1]
        if not self.pool._initialized:
            self.pool.initialize(seed_uniform=True)

        x_c = x.contiguous()
        ids_c = ids.to(torch.int32).contiguous()
        weights_c = weights.float().contiguous()
        valid_buf = None if valid_tokens is None else valid_tokens.to(torch.int32).reshape(1)
        ctx = self._get_context(rows, topk, x_c.dtype)

        slot_table = self.pool.layer_slot_table(self.layer_id)
        histogram = self.pool.layer_histogram(self.layer_id)

        # 1. Route split: hit_meta / hit_order / hit_route_idx / miss_ids / histogram
        self.kernel_ops.route_split(
            ids_c,
            slot_table,
            valid_buf,
            ctx.hit_meta,
            ctx.hit_order,
            ctx.hit_route_idx,
            ctx.miss_ids,
            histogram,
            capacity=self.pool.capacity,
            track=track,
            scratch_ctx=ctx,
        )

        # 2. Launch async CPU QuaRotG32MoE callback on miss_ids (non-blocking!)
        cpu_ticket = self.bridge.start(x_c, ctx.miss_ids, weights_c)

        # 3. Concurrently on NPU: H32 quant -> gather -> w13 -> swiglu_h32 -> w2 -> combine
        if quantized_input is None:
            self.dsv41.h32_quant(x_c, ctx.qx, ctx.scales, False, None)
            qx, scales = ctx.qx, ctx.scales
        else:
            qx, scales = quantized_input

        shared_out = None
        aux_done = None
        if shared_fn is not None and self.use_aux_stream and self._aux_stream is not None:
            main_stream = torch.npu.current_stream(self.device)
            fork_ev = torch.npu.Event()
            fork_ev.record(main_stream)
            self._aux_stream.wait_event(fork_ev)
            with torch.npu.stream(self._aux_stream):
                shared_out = shared_fn(x_c, (qx, scales))
                if shared_out is not None:
                    shared_out.record_stream(main_stream)
                aux_done = torch.npu.Event()
                aux_done.record(self._aux_stream)

        self.kernel_ops.gather_qint8(
            qx,
            scales,
            ctx.hit_order,
            ctx.hit_meta,
            ctx.sorted_qx,
            ctx.sorted_scales,
            inverse=ctx.inverse,
            topk=topk,
        )
        self.dsv41.int4_g32_a8(
            ctx.sorted_qx,
            *self.pool.gate_up_weights,
            ctx.sorted_scales,
            ctx.hit_meta,
            ctx.gate_up,
            ctx.scratch,
            False,
        )
        count_view = ctx.hit_meta[1:2]
        swiglu_h32_activation(
            ctx.gate_up,
            self.limit,
            self.interleaved,
            out_codes=ctx.qmid,
            out_scales=ctx.smid,
            mid_pad=ctx.mid_pad,
            qmid_pad=ctx.qmid_pad,
            count=count_view,
            dsv41_lib=self.dsv41,
        )
        self.dsv41.int4_g32_a8(
            ctx.qmid,
            *self.pool.down_weights,
            ctx.smid,
            ctx.hit_meta,
            ctx.values,
            ctx.scratch,
            False,
        )
        self.kernel_ops.weighted_combine(
            ctx.values,
            weights_c,
            ctx.hit_order,
            ctx.hit_route_idx,
            ctx.hit_meta,
            ctx.hit_out,
            out_hit_ids=ctx.out_hit_ids,
            inverse=ctx.inverse,
        )

        if shared_fn is not None:
            if aux_done is not None:
                torch.npu.current_stream(self.device).wait_event(aux_done)
            else:
                shared_out = shared_fn(x_c, (qx, scales))

        # 4. Join CPU callback -> combine NPU hits + CPU misses
        cpu_out = self.bridge.finish(cpu_ticket)
        routed = ctx.hit_out.to(x_c.dtype) + cpu_out

        if return_separate_shared:
            return routed, shared_out
        return routed if shared_out is None else routed + shared_out

    __call__ = forward
