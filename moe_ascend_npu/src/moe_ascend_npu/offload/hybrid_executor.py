"""Graph-safe dual-path G32 MoE executor (NPU cached hits + async CPU misses).

Execution sequence per layer in Decode / Verify:
  1. ``g32_cache_route_split`` -> ``hit_meta, hit_order, hit_route_idx, miss_ids, histogram``
  2. Launch async CPU ``QuaRotG32MoE`` callback on ``miss_ids`` (non-blocking, overlaps NPU)
  3. Concurrently on NPU:
       - ``h32_quant(x, False)`` (skipped if caller shares codes with NPU shared expert)
       - ``g32_cache_gather_qint8``
       - SGLang 1C2V ``dsv41::int4_g32_a8`` (gate+up ``w13``)
       - ``swiglu_h32`` (clipped or unclipped; native fused for I%64==0 in [64, 5120])
       - SGLang 1C2V ``dsv41::int4_g32_a8`` (down ``w2``)
       - ``g32_cache_weighted_combine`` -> ``hit_out``
       - Optional NPU shared expert (inline or on auxiliary NPU stream)
  4. Join CPU callback -> direct BF16/FP16 H2D into static ``cpu_out`` ->
     ``output = hit_out + cpu_out`` (+ ``shared_out`` if provided).

Memory architecture:
  All layers bound to the same ``UnifiedG32ExpertPool`` execute sequentially on
  the same NPU stream (both eager and inside captured NPU Graphs). They share a
  single pool-scoped ``_SharedHybridWorkspace`` owning:
    - ONE 1C2V GEMM ``scratch`` buffer across all layers AND all captured shapes
      (reclaiming ~5.7 GiB on 48L Qwen3.8 and ~3.6 GiB on 40L DeepSeek-V4.1),
    - ONE fixed-address ``_HybridContext`` per ``(stream_id, rows, topk, dtype)``
      across all layers, with fallback/padding buffers omitted when native ops apply.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from typing import Callable

import torch
import torch_npu  # noqa: F401

from moe_ascend_npu.offload.bridge import CPUBridge
from moe_ascend_npu.offload.expert_cache import UnifiedG32ExpertPool
from moe_ascend_npu.offload.quarot_prefill import (
    _call_precompile_swiglu,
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
    """Adapter over native g32_cache ops with a Graph-safe Ascend C fallback."""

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

    def precompile(self, *, include_fp16_in: bool = False) -> None:
        if self.use_native and not self._native_precompiled:
            self.offload.precompile_g32_cache(
                self.device.index, True, True, bool(include_fp16_in)
            )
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
        inverse: torch.Tensor | None,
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
        out_hit_ids: torch.Tensor | None,
        inverse: torch.Tensor | None,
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
    hit_order: torch.Tensor
    hit_route_idx: torch.Tensor
    miss_ids: torch.Tensor
    gate_up: torch.Tensor
    values: torch.Tensor
    hit_out: torch.Tensor
    cpu_out: torch.Tensor
    scratch: torch.Tensor
    # G32-only buffers (None for native MXFP4)
    qx: torch.Tensor | None = None
    scales: torch.Tensor | None = None
    sorted_qx: torch.Tensor | None = None
    sorted_scales: torch.Tensor | None = None
    qmid: torch.Tensor | None = None
    smid: torch.Tensor | None = None
    mid_pad: torch.Tensor | None = None
    qmid_pad: torch.Tensor | None = None
    # MXFP4-only buffers (None for G32)
    sorted_x_f16: torch.Tensor | None = None
    mid_f16: torch.Tensor | None = None
    gather_inverse: torch.Tensor | None = None
    mxfp4_workspace: torch.Tensor | None = None
    cpu_out_fp32: torch.Tensor | None = None
    # Fallback-only buffers (None when native g32_cache ops are active)
    meta_local: torch.Tensor | None = None
    out_hit_ids: torch.Tensor | None = None
    counts: torch.Tensor | None = None
    offsets: torch.Tensor | None = None
    bucket_ws: torch.Tensor | None = None
    inverse: torch.Tensor | None = None
    zero_i32: torch.Tensor | None = None
    neg1_i32: torch.Tensor | None = None
    entry_idx: torch.Tensor | None = None
    row_idx: torch.Tensor | None = None


@dataclass
class _SharedHybridWorkspace:
    """Pool-scoped fixed-address workspace shared sequentially across all MoE layers."""

    scratch: torch.Tensor
    graph_contexts: dict[tuple[int, int, int, torch.dtype, bool], _HybridContext] = field(default_factory=dict)
    eager_contexts: dict[tuple[int, int, torch.dtype, bool], _HybridContext] = field(default_factory=dict)
    warmed_backends: set[tuple] = field(default_factory=set)
    native_swiglu_ok: dict[tuple[bool, bool, int], bool] = field(default_factory=dict)
    mxfp4_swiglu_ops: dict[float, object] = field(default_factory=dict)
    narrow_cpu_out_ok: bool | None = None
    aux_stream: torch.npu.Stream | None = None


def _get_shared_workspace(
    pool: UnifiedG32ExpertPool,
    scratch_bytes: int,
    device: torch.device,
) -> _SharedHybridWorkspace:
    ws: _SharedHybridWorkspace | None = getattr(pool, "_hybrid_workspace", None)
    if ws is None:
        ws = _SharedHybridWorkspace(
            scratch=torch.empty(scratch_bytes, dtype=torch.uint8, device=device),
        )
        pool._hybrid_workspace = ws
    elif ws.scratch.numel() < scratch_bytes:
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("cannot grow shared hybrid scratch during NPU Graph capture")
        ws.scratch = torch.empty(scratch_bytes, dtype=torch.uint8, device=device)
    return ws


class HybridG32Executor:
    """Graph-safe dual-path G32 MoE executor for one layer sharing a ``UnifiedG32ExpertPool``."""

    def __init__(
        self,
        pool: UnifiedG32ExpertPool,
        layer_id: int,
        bridge: CPUBridge,
        *,
        limit: float = 10.0,
        mid_hadamard: int = 32,
        backend: str = "auto",
        use_aux_stream: bool | None = None,
    ):
        self.pool = pool
        self.layer_id = int(layer_id)
        self.bridge = bridge
        self.limit = float(limit)
        if not math.isfinite(self.limit) or self.limit < 0.0:
            raise ValueError(f"HybridG32Executor limit must be finite >= 0, got {limit}")
        self.clipped = self.limit > 0.0
        self.device = pool.device
        self.h = pool.h
        self.i = pool.i
        self.weight_format = pool.weight_format
        self.is_mxfp4 = pool.is_mxfp4
        self.mid_hadamard = int(mid_hadamard)
        if not self.is_mxfp4:
            if self.mid_hadamard not in (32, 128):
                raise ValueError(f"HybridG32Executor mid_hadamard must be 32 or 128, got {mid_hadamard}")
            if self.mid_hadamard == 128 and self.i % 128 != 0:
                raise ValueError(f"HybridG32Executor mid_hadamard=128 requires I%128==0, got I={self.i}")
        elif not self.clipped:
            raise ValueError(f"HybridG32Executor MXFP4 requires positive SwiGLU limit, got {limit}")
        self.interleaved = (self.i % 256 == 0)
        self.i_pad = self.i if self.interleaved else h32_padded_width(self.i)
        self.kernel_ops = G32CacheKernelOps(device=self.device, backend=backend)
        self.dsv41 = self.kernel_ops.dsv41
        if self.is_mxfp4:
            from moe_ascend_npu.offload.mxfp4_grouped_prefill import (
                mxfp4_quant_gmm_workspace_elements,
            )

            self._mxfp4_ws_elems = mxfp4_quant_gmm_workspace_elements(
                self.dsv41, self.h, self.i, self.device.index
            )
            self._gmm_cores = int(self.dsv41.quant_gmm_cores(self.device.index))
            self.scratch_bytes = self._mxfp4_ws_elems * 2
        else:
            self._mxfp4_ws_elems = 0
            self._gmm_cores = 0
            self.scratch_bytes = max(
                int(self.dsv41.int4_g32_a8_scratch(self.h, 2 * self.i, self.device.index)),
                int(self.dsv41.int4_g32_a8_scratch(self.i, self.h, self.device.index)),
            )
        self._ws = _get_shared_workspace(self.pool, self.scratch_bytes, self.device)
        if self.is_mxfp4:
            self._mxfp4_swiglu_op = self._ws.mxfp4_swiglu_ops.get(self.limit)
            if self._mxfp4_swiglu_op is None:
                from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.elementwise import (
                    PackedClippedSwiGLU,
                )

                self._mxfp4_swiglu_op = PackedClippedSwiGLU(
                    dimension=self.i, limit=self.limit, dtype="f16", prefix=True
                )
                self._ws.mxfp4_swiglu_ops[self.limit] = self._mxfp4_swiglu_op
        else:
            self._mxfp4_swiglu_op = None
        if use_aux_stream is None:
            use_aux_stream = os.environ.get("MOE_SHARED_AUX_STREAM", "0") == "1"
        self.use_aux_stream = bool(use_aux_stream)
        if self.use_aux_stream and self._ws.aux_stream is None:
            self._ws.aux_stream = torch.npu.Stream(device=self.device)
        self._aux_stream: torch.npu.Stream | None = (
            self._ws.aux_stream if self.use_aux_stream else None
        )
        # Share per-shape contexts across all layers bound to the same pool!
        self._graph_contexts = self._ws.graph_contexts
        self._eager_contexts = self._ws.eager_contexts
        self._has_direct_bridge = (
            isinstance(self.bridge, CPUBridge)
            and hasattr(torch.ops, "nanovllm")
            and hasattr(torch.ops.nanovllm, "mxfp4_moe_npu_start")
            and hasattr(torch.ops.nanovllm, "mxfp4_moe_npu_wait_out")
        )

    def _supports_native_swiglu(self) -> bool:
        key = (self.interleaved, self.clipped, self.mid_hadamard)
        cached = self._ws.native_swiglu_ok.get(key)
        if cached is not None:
            return cached
        ok = False
        if 64 <= self.i <= 5120 and self.i % 64 == 0 and hasattr(self.dsv41, "swiglu_h32_quant"):
            ok = _call_precompile_swiglu(
                self.dsv41, self.i, True, self.interleaved, self.clipped, self.mid_hadamard
            )
        self._ws.native_swiglu_ok[key] = ok
        return ok

    def _allocate_context(self, rows: int, topk: int, dtype: torch.dtype) -> _HybridContext:
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError(
                f"warm HybridG32Executor for (rows={rows}, topk={topk}) before NPU Graph capture"
            )
        num_experts = self.pool.num_experts
        capacity = self.pool.capacity
        total_routes = rows * topk
        dev = self.device
        use_native = self.kernel_ops.use_native
        # Native route_split buckets by local expert e in [0, E) and emits at most min(E, capacity) groups.
        meta_entries = capacity if use_native else max(num_experts, capacity)
        hit_meta = torch.zeros(4 * (meta_entries + 1), dtype=torch.int32, device=dev)
        hit_meta[3] = 1
        hit_out_dtype = torch.bfloat16 if dtype == torch.bfloat16 else torch.float32

        if self.is_mxfp4:
            ctx = _HybridContext(
                rows=rows,
                topk=topk,
                dtype=dtype,
                hit_meta=hit_meta,
                hit_order=torch.empty(total_routes, dtype=torch.int32, device=dev),
                hit_route_idx=torch.empty(total_routes, dtype=torch.int32, device=dev),
                miss_ids=torch.empty((rows, topk), dtype=torch.int32, device=dev),
                gate_up=torch.empty((total_routes, 2 * self.i), dtype=torch.float16, device=dev),
                values=torch.empty((total_routes, self.h), dtype=torch.float16, device=dev),
                hit_out=torch.empty((rows, self.h), dtype=hit_out_dtype, device=dev),
                cpu_out=torch.empty((rows, self.h), dtype=dtype, device=dev),
                scratch=self._ws.scratch,
                sorted_x_f16=torch.empty((total_routes, self.h), dtype=torch.float16, device=dev),
                mid_f16=torch.empty((total_routes, self.i), dtype=torch.float16, device=dev),
                gather_inverse=torch.empty(total_routes, dtype=torch.int32, device=dev),
                mxfp4_workspace=self._ws.scratch[: self._mxfp4_ws_elems * 2].view(torch.float16),
            )
        else:
            native_swiglu = self._supports_native_swiglu()
            need_pad = (self.mid_hadamard == 32) and (not self.interleaved) and (not native_swiglu)
            ctx = _HybridContext(
                rows=rows,
                topk=topk,
                dtype=dtype,
                hit_meta=hit_meta,
                hit_order=torch.empty(total_routes, dtype=torch.int32, device=dev),
                hit_route_idx=torch.empty(total_routes, dtype=torch.int32, device=dev),
                miss_ids=torch.empty((rows, topk), dtype=torch.int32, device=dev),
                gate_up=torch.empty((total_routes, 2 * self.i), dtype=torch.bfloat16, device=dev),
                values=torch.empty((total_routes, self.h), dtype=torch.bfloat16, device=dev),
                hit_out=torch.empty((rows, self.h), dtype=hit_out_dtype, device=dev),
                cpu_out=torch.empty((rows, self.h), dtype=dtype, device=dev),
                scratch=self._ws.scratch,
                qx=torch.empty((rows, self.h), dtype=torch.int8, device=dev),
                scales=torch.empty(rows, dtype=torch.float32, device=dev),
                sorted_qx=torch.empty((total_routes, self.h), dtype=torch.int8, device=dev),
                sorted_scales=torch.empty(total_routes, dtype=torch.float32, device=dev),
                qmid=torch.empty((total_routes, self.i), dtype=torch.int8, device=dev),
                smid=torch.empty(total_routes, dtype=torch.float32, device=dev),
                mid_pad=(
                    torch.zeros((total_routes, self.i_pad), dtype=torch.bfloat16, device=dev)
                    if need_pad
                    else None
                ),
                qmid_pad=(
                    torch.empty((total_routes, self.i_pad), dtype=torch.int8, device=dev)
                    if need_pad
                    else None
                ),
            )
        if not use_native:
            meta_local = torch.zeros(4 * (num_experts + 1), dtype=torch.int32, device=dev)
            meta_local[3] = 1
            ctx.meta_local = meta_local
            ctx.out_hit_ids = torch.empty((rows, topk), dtype=torch.int32, device=dev)
            ctx.counts = torch.empty(num_experts, dtype=torch.int32, device=dev)
            ctx.offsets = torch.empty(num_experts + 1, dtype=torch.int32, device=dev)
            ctx.bucket_ws = torch.empty(
                (min(self.kernel_ops.cores, num_experts), (num_experts + 15) // 16 * 16),
                dtype=torch.int32,
                device=dev,
            )
            ctx.inverse = torch.empty(total_routes, dtype=torch.int32, device=dev)
            ctx.zero_i32 = torch.zeros(1, dtype=torch.int32, device=dev)
            ctx.neg1_i32 = torch.full((1,), -1, dtype=torch.int32, device=dev)
            ctx.entry_idx = torch.arange(num_experts, dtype=torch.int32, device=dev)
            ctx.row_idx = torch.arange(rows, dtype=torch.int32, device=dev)

        self._warm_kernels(ctx)
        return ctx

    def _warm_kernels(self, ctx: _HybridContext) -> None:
        use_native = self.kernel_ops.use_native
        if self.is_mxfp4:
            self.kernel_ops.precompile(include_fp16_in=True)
            warm_key = ("mxfp4", use_native, self.limit)
            if warm_key not in self._ws.warmed_backends and ctx.rows > 0:
                for bm in (16, 128, 256):
                    self.dsv41.prepare_quant_gmm(
                        ctx.sorted_x_f16[:1],
                        *self.pool.gate_up_weights,
                        ctx.hit_meta,
                        ctx.gate_up[:1],
                        ctx.mxfp4_workspace,
                        bm,
                    )
                    self.dsv41.prepare_quant_gmm(
                        ctx.mid_f16[:1],
                        *self.pool.down_weights,
                        ctx.hit_meta,
                        ctx.values[:1],
                        ctx.mxfp4_workspace,
                        bm,
                    )
                self._ws.warmed_backends.add(warm_key)
            # Per-shape precompile for Graph-safe route_gather & prefix SwiGLU
            if ctx.rows > 0:
                self._mxfp4_swiglu_op.bind(
                    ctx.gate_up, out=ctx.mid_f16, rows=ctx.hit_meta[1:2]
                )
                if hasattr(self.dsv41, "prepare_route_gather"):
                    gather_order = ctx.hit_route_idx if use_native else ctx.hit_order
                    gather_inv = ctx.gather_inverse if use_native else ctx.inverse
                    x_dummy = (
                        ctx.cpu_out
                        if ctx.cpu_out.dtype == torch.bfloat16
                        else torch.empty((ctx.rows, self.h), dtype=torch.bfloat16, device=self.device)
                    )
                    self.dsv41.prepare_route_gather(
                        x_dummy, gather_order, ctx.hit_meta, ctx.sorted_x_f16, gather_inv, ctx.topk
                    )
            return

        warm_key = ("g32", use_native, self.mid_hadamard, self.clipped)
        if warm_key in self._ws.warmed_backends:
            return
        self.kernel_ops.precompile(include_fp16_in=False)
        self.dsv41.precompile_h32_quant(self.h, True, False)
        if self._supports_native_swiglu():
            _call_precompile_swiglu(
                self.dsv41, self.i, True, self.interleaved, self.clipped, self.mid_hadamard
            )
        elif self.mid_hadamard == 32:
            if self.interleaved:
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
        self._ws.warmed_backends.add(warm_key)

    def prepare(self, rows: int, topk: int, dtype: torch.dtype = torch.bfloat16) -> _HybridContext:
        """Preallocate fixed-address shared Graph buffers and JIT kernels before capture."""
        stream_id = int(torch.npu.current_stream(self.device).npu_stream)
        key = (stream_id, int(rows), int(topk), dtype, self.kernel_ops.use_native)
        ctx = self._graph_contexts.get(key)
        if ctx is None:
            ctx = self._allocate_context(int(rows), int(topk), dtype)
            self._graph_contexts[key] = ctx
        return ctx

    def _get_context(self, rows: int, topk: int, dtype: torch.dtype) -> _HybridContext:
        stream_id = int(torch.npu.current_stream(self.device).npu_stream)
        use_native = self.kernel_ops.use_native
        gkey = (stream_id, rows, topk, dtype, use_native)
        ctx = self._graph_contexts.get(gkey)
        if ctx is not None:
            return ctx
        capturing = torch.npu.is_current_stream_capturing()
        ekey = (stream_id, topk, dtype, use_native)
        if capturing:
            ectx = self._eager_contexts.get(ekey)
            if ectx is not None and ectx.rows == rows:
                self._graph_contexts[gkey] = ectx
                del self._eager_contexts[ekey]
                return ectx
            raise RuntimeError(
                f"HybridG32Executor shape (rows={rows}, topk={topk}) not prepared before NPU Graph capture"
            )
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
        # Native g32_cache_route_split bounds M*K <= 8192 (Decode/Verify batches).
        # Medium eager incremental prefills (e.g. M=997, K=10) are chunked cleanly.
        max_native_rows = max(1, 8192 // max(1, topk))
        if (
            self.kernel_ops.use_native
            and rows > max_native_rows
            and valid_tokens is None
            and not torch.npu.is_current_stream_capturing()
        ):
            routed_out = torch.empty_like(x)
            shared_out = torch.empty_like(x) if (shared_fn is not None and return_separate_shared) else None
            for s in range(0, rows, max_native_rows):
                e = min(s + max_native_rows, rows)
                q_sub = None if quantized_input is None else (quantized_input[0][s:e], quantized_input[1][s:e])
                sub = self.forward(
                    x[s:e],
                    ids[s:e],
                    weights[s:e],
                    valid_tokens=None,
                    quantized_input=q_sub,
                    shared_fn=shared_fn,
                    return_separate_shared=return_separate_shared,
                    track=track,
                )
                if return_separate_shared:
                    routed_out[s:e], sh_sub = sub
                    if shared_out is not None and sh_sub is not None:
                        shared_out[s:e] = sh_sub
                else:
                    routed_out[s:e] = sub
            return (routed_out, shared_out) if return_separate_shared else routed_out

        x_c = x if x.is_contiguous() else x.contiguous()
        ids_c = (
            ids
            if (ids.dtype == torch.int32 and ids.is_contiguous())
            else ids.to(torch.int32).contiguous()
        )
        weights_c = (
            weights
            if (weights.dtype == torch.float32 and weights.is_contiguous())
            else weights.float().contiguous()
        )
        valid_buf = (
            None
            if valid_tokens is None
            else (
                valid_tokens
                if (
                    valid_tokens.dtype == torch.int32
                    and valid_tokens.ndim == 1
                    and valid_tokens.numel() == 1
                )
                else valid_tokens.to(torch.int32).reshape(1)
            )
        )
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

        # 2. Launch async CPU MoE callback on miss_ids (non-blocking, zero dynamic alloc!)
        use_direct, cpu_ticket = self._launch_cpu_miss(x_c, ctx, weights_c)

        # 3. Concurrently on NPU: resident hits (+ optional shared expert overlap)
        shared_q = None
        if not self.is_mxfp4:
            if quantized_input is None:
                self.dsv41.h32_quant(x_c, ctx.qx, ctx.scales, False, None)
                shared_q = (ctx.qx, ctx.scales)
            else:
                shared_q = quantized_input

        shared_out, aux_done = self._launch_aux_shared(shared_fn, x_c, shared_q)
        if self.is_mxfp4:
            self._run_npu_hits_mxfp4(ctx, x_c, weights_c, topk)
        else:
            self._run_npu_hits_g32(ctx, shared_q[0], shared_q[1], weights_c, topk)

        if shared_fn is not None:
            if aux_done is not None:
                torch.npu.current_stream(self.device).wait_event(aux_done)
            else:
                shared_out = shared_fn(x_c, shared_q)

        # 4. Join CPU callback -> direct BF16/FP16 H2D into static ctx.cpu_out (zero cast kernel!)
        cpu_out = self._join_cpu_miss(use_direct, cpu_ticket, x_c, ctx)
        hit_out = ctx.hit_out if ctx.hit_out.dtype == x_c.dtype else ctx.hit_out.to(x_c.dtype)
        routed = torch.add(hit_out, cpu_out)

        if return_separate_shared:
            return routed, shared_out
        if shared_out is not None:
            routed.add_(shared_out)
        return routed

    def _launch_cpu_miss(self, x_c: torch.Tensor, ctx: _HybridContext, weights_c: torch.Tensor):
        use_direct = self._has_direct_bridge and (
            x_c.dtype == torch.float32 or self._ws.narrow_cpu_out_ok is not False
        )
        if use_direct:
            cpu_ctx = self.bridge.context(x_c, ctx.miss_ids)
            torch.ops.nanovllm.mxfp4_moe_npu_start(x_c, ctx.miss_ids, weights_c, cpu_ctx)
            return True, cpu_ctx
        return False, self.bridge.start(x_c, ctx.miss_ids, weights_c)

    def _join_cpu_miss(
        self, use_direct: bool, cpu_ticket, x_c: torch.Tensor, ctx: _HybridContext
    ) -> torch.Tensor:
        if not use_direct:
            return self.bridge.finish(cpu_ticket)
        if self._ws.narrow_cpu_out_ok is None and x_c.dtype != torch.float32:
            try:
                torch.ops.nanovllm.mxfp4_moe_npu_wait_out(ctx.cpu_out, cpu_ticket)
                self._ws.narrow_cpu_out_ok = True
                cpu_out = ctx.cpu_out
            except RuntimeError:
                self._ws.narrow_cpu_out_ok = False
                if ctx.cpu_out_fp32 is None:
                    ctx.cpu_out_fp32 = torch.empty(
                        (ctx.rows, self.h), dtype=torch.float32, device=self.device
                    )
                torch.ops.nanovllm.mxfp4_moe_npu_wait_out(ctx.cpu_out_fp32, cpu_ticket)
                cpu_out = ctx.cpu_out_fp32.to(x_c.dtype)
        else:
            torch.ops.nanovllm.mxfp4_moe_npu_wait_out(ctx.cpu_out, cpu_ticket)
            cpu_out = ctx.cpu_out
        self.bridge.record_use(cpu_ticket, x_c.device)
        return cpu_out

    def _launch_aux_shared(self, shared_fn, x_c: torch.Tensor, shared_q):
        if shared_fn is None or not self.use_aux_stream or self._aux_stream is None:
            return None, None
        main_stream = torch.npu.current_stream(self.device)
        fork_ev = torch.npu.Event()
        fork_ev.record(main_stream)
        self._aux_stream.wait_event(fork_ev)
        with torch.npu.stream(self._aux_stream):
            shared_out = shared_fn(x_c, shared_q)
            if shared_out is not None:
                shared_out.record_stream(main_stream)
            aux_done = torch.npu.Event()
            aux_done.record(self._aux_stream)
        return shared_out, aux_done

    def _run_npu_hits_g32(
        self,
        ctx: _HybridContext,
        qx: torch.Tensor,
        scales: torch.Tensor,
        weights_c: torch.Tensor,
        topk: int,
    ) -> None:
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
        swiglu_h32_activation(
            ctx.gate_up,
            self.limit,
            self.interleaved,
            out_codes=ctx.qmid,
            out_scales=ctx.smid,
            mid_pad=ctx.mid_pad,
            qmid_pad=ctx.qmid_pad,
            count=ctx.hit_meta[1:2],
            mid_hadamard=self.mid_hadamard,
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

    def _run_npu_hits_mxfp4(
        self,
        ctx: _HybridContext,
        x_c: torch.Tensor,
        weights_c: torch.Tensor,
        topk: int,
    ) -> None:
        x_bf16 = x_c if x_c.dtype == torch.bfloat16 else x_c.to(torch.bfloat16)
        use_native = self.kernel_ops.use_native
        gather_order = ctx.hit_route_idx if use_native else ctx.hit_order
        gather_inv = ctx.gather_inverse if use_native else ctx.inverse
        self.dsv41.route_gather(
            x_bf16, gather_order, ctx.hit_meta, ctx.sorted_x_f16, gather_inv, int(topk)
        )
        total_routes = ctx.rows * topk
        if ctx.rows <= 16:
            bm_gu = bm_dn = 16
        else:
            est_active = max(1, min(self.pool.capacity, total_routes))
            bm_gu = int(
                self.dsv41.quant_gmm_select(
                    self.h, 2 * self.i, total_routes, total_routes / est_active, ctx.rows, self._gmm_cores
                )
            )
            bm_dn = int(
                self.dsv41.quant_gmm_select(
                    self.i, self.h, total_routes, total_routes / est_active, ctx.rows, self._gmm_cores
                )
            )
        self.dsv41.quant_gmm(
            ctx.sorted_x_f16,
            *self.pool.gate_up_weights,
            ctx.hit_meta,
            ctx.gate_up,
            ctx.mxfp4_workspace,
            bm_gu,
        )
        self._mxfp4_swiglu_op(ctx.gate_up, out=ctx.mid_f16, rows=ctx.hit_meta[1:2])
        self.dsv41.quant_gmm(
            ctx.mid_f16,
            *self.pool.down_weights,
            ctx.hit_meta,
            ctx.values,
            ctx.mxfp4_workspace,
            bm_dn,
        )
        self.kernel_ops.weighted_combine(
            ctx.values,
            weights_c,
            ctx.hit_order,
            ctx.hit_route_idx,
            ctx.hit_meta,
            ctx.hit_out,
            out_hit_ids=ctx.out_hit_ids,
            inverse=gather_inv,
        )

    __call__ = forward
