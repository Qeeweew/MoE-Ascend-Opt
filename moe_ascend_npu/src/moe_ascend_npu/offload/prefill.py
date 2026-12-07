"""Bounded pinned/H2D/AIV/Cube pipeline, shared across all model layers.

Host data is always compressed. CPU NUMA workers repack only active experts;
activations, routing permutation, intermediate values and FP32 sums stay NPU.

Streaming Co-Residency (with ``UnifiedG32ExpertPool``):
  1. Already-resident experts skip CPU staging and PCIe H2D completely and
     execute directly from their fixed NPU decode cache panels in batched
     grouped ``dsv41::int4_g32_a8`` tiles.
  2. Non-resident small/medium G32 experts are grouped into contiguous
     super-slots (~16-30 MiB per DMA transfer) to eliminate per-expert Python,
     Future, event, and kernel-launch overhead and saturate PCIe Gen4 x16.
  3. Top-ranked newly streamed experts are promoted directly from the NPU
     transfer ring into decode cache slots via on-device HBM->HBM copy
     (1.6 TB/s, zero extra PCIe traffic) and published cleanly in stream order.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from threading import Lock

import torch
import torch_npu  # noqa: F401

from moe_ascend_npu.offload.prefill_ops import MXFP4PrefillOps
from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import npu_device
from moe_ascend_npu.offload.numa import (
    NumaPinnedBuffer,
    node_cpus,
    prefill_numa_node,
)


logger = logging.getLogger(__name__)

# Super-slot auto-sizing targets ~24-30 MiB per contiguous PCIe DMA while keeping
# large experts (e.g. DeepSeek-V4.1 at 17.44 MiB) at G=1 for zero regression.
_SUPER_SLOT_TARGET_BYTES = 30 * 1024 * 1024
_LARGE_EXPERT_BYTES = 12 * 1024 * 1024
_MAX_AUTO_GROUP_SIZE = 16
_MAX_GROUPED_RING_SLOTS = 4

# Auto-scaled batched tile activation scratch budget (~112 MiB -> tile=8192 for
# Qwen4/Qwen3.8 and tile=4096 for DeepSeek-V4.1) when caller passes tile_rows>=1024.
_BATCH_TILE_SCRATCH_BUDGET = 112 * 1024 * 1024
_MAX_AUTO_BATCH_TILE_ROWS = 8192


def _resolve_expert_group_size(weight_format: str, expert_bytes: int, num_experts: int) -> int:
    if weight_format != "quarot_g32":
        return 1
    env = os.environ.get("MOE_PREFILL_EXPERT_GROUP_SIZE", "").strip()
    if env:
        val = int(env)
        if val < 1:
            raise ValueError(f"MOE_PREFILL_EXPERT_GROUP_SIZE must be >= 1, got {val}")
        return min(val, max(1, int(num_experts)))
    if expert_bytes >= _LARGE_EXPERT_BYTES:
        return 1
    auto = max(1, min(_MAX_AUTO_GROUP_SIZE, _SUPER_SLOT_TARGET_BYTES // max(1, int(expert_bytes))))
    return min(auto, max(1, int(num_experts)))


def _resolve_batch_tile_rows(
    weight_format: str, tile_rows: int, hidden: int, intermediate: int
) -> int:
    if weight_format != "quarot_g32":
        return int(tile_rows)
    env = os.environ.get("MOE_PREFILL_BATCH_TILE_ROWS", "").strip()
    if env:
        val = int(env)
        if val < 8 or val % 8 != 0:
            raise ValueError(f"MOE_PREFILL_BATCH_TILE_ROWS must be >= 8 and divisible by 8, got {val}")
        return val
    # Respect small explicit tile sizes (used by multi-tile unit tests).
    if tile_rows < 1024:
        return int(tile_rows)
    # Activation buffers per tile row: qx (H) + gu (4*I) + qmid (I) + smid (4) + y (2*H)
    bytes_per_row = 3 * int(hidden) + 5 * int(intermediate) + 4
    budget_rows = (_BATCH_TILE_SCRATCH_BUDGET // max(1, bytes_per_row) // 1024) * 1024
    return max(int(tile_rows), min(_MAX_AUTO_BATCH_TILE_ROWS, budget_rows))


@dataclass
class PrefillTicket:
    future: object
    output: torch.Tensor
    dtype: torch.dtype
    quantized_input: tuple[torch.Tensor, torch.Tensor] | None = None
    resident_skips: int = 0
    streamed_experts: int = 0
    promoted_experts: int = 0
    pcie_bytes_saved: int = 0


class _TransferRing:
    """One serialized set of host/device slots for matching target and draft layers."""

    def __init__(self, device, capacity, slots, numa_node):
        if slots < 2:
            raise ValueError("at least two transfer slots are required")
        self.numa_node, self.capacity = numa_node, capacity
        self.h2d = (torch.npu.Stream(device=device), torch.npu.Stream(device=device))
        self.host_owners = []
        try:
            for _ in range(slots):
                self.host_owners.append(NumaPinnedBuffer(capacity, numa_node, device=device))
            self.packed = [torch.empty(capacity, dtype=torch.uint8, device=device) for _ in range(slots)]
        except BaseException:
            for owner in self.host_owners:
                owner.close()
            raise
        self.copied = [torch.npu.Event() for _ in range(slots)]
        self.retired = [torch.npu.Event() for _ in range(slots)]
        self.used = [False] * slots
        self.cpu_affinity = node_cpus(numa_node) & os.sched_getaffinity(0)
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="moe-prefill", initializer=self._bind
        )
        self.producer = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="moe-weights", initializer=self._bind
        )

    def _bind(self):
        if self.cpu_affinity:
            os.sched_setaffinity(0, self.cpu_affinity)


class _Workspace:
    def __init__(self, ops, tile_rows, ring, *, group_size: int = 1):
        from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.router import Router

        self.ops, self.tile_rows, self.ring = ops, tile_rows, ring
        self.group_size = max(1, int(group_size))
        self.slots = len(ring.packed)
        self.router = Router(device=ops.device)
        self.prepared_topk = set()
        self.compute = torch.npu.Stream(device=ops.device)
        # Only the format's live prefix (1 expert or group_size experts) is exported/transferred.
        self.numa_node = ring.numa_node
        self.host_owners = ring.host_owners
        slot_bytes = ops.bytes * self.group_size
        self.host = [owner.tensor[:slot_bytes] for owner in ring.host_owners]
        self.packed = [slot[:slot_bytes] for slot in ring.packed]

    def _stage(self, engine, expert, slot, retired):
        with torch.npu.device(self.ops.device):
            if retired is not None:
                retired.synchronize()
            # Copies use the existing 4x20 NUMA workers. This coordinator does
            # not add compute workers and never expands the packed payload.
            engine.copy_expert_packed_npu(expert, self.host[slot])

    def prepare_inputs(self, inputs, order, weights, live):
        return inputs

    @torch.inference_mode()
    def execute(
        self,
        engine,
        inputs,
        order,
        weights,
        active,
        output,
        input_ready,
        limit,
        *,
        cache_pool=None,
        layer_id=None,
        resident_map=None,
        promotions=None,
    ):
        with torch.npu.device(self.ops.device):
            resident_map = resident_map or {}
            promotions = promotions or []
            promo_by_expert = {swap.incoming[1]: swap for swap in promotions}

            resident_active = [entry for entry in active if entry[0] in resident_map]
            streamed_active = [entry for entry in active if entry[0] not in resident_map]
            pending = {}

            def stage(number, copied):
                slot = number % self.slots
                pending[number] = self.ring.producer.submit(
                    self._stage, engine, streamed_active[number][0], slot, copied
                )

            # For long transfers, let two independent DMAs read different
            # slots. Each slot retains its own copy and final-consumer event.
            dma_streams = len(self.ring.h2d) if len(streamed_active) >= 2 * self.slots else 1
            try:
                # Start CPU staging of missed experts BEFORE executing resident
                # experts so PCIe/CPU staging overlaps resident NPU Cube GEMMs!
                for number in range(min(self.slots, len(streamed_active))):
                    stage(number, self.ring.copied[number] if self.ring.used[number] else None)

                self.compute.wait_event(input_ready)
                if cache_pool is not None and getattr(cache_pool, "_publication_event", None) is not None:
                    self.compute.wait_event(cache_pool._publication_event)

                with torch.npu.stream(self.compute):
                    for t in (*inputs, order, weights, output):
                        t.record_stream(self.compute)
                    output.zero_()
                    if active:
                        live = max(first + count for _, first, count in active)
                        inputs = self.prepare_inputs(inputs, order, weights, live)
                    # 1. Zero-PCIe resident skip: execute directly from Decode cache pool
                    if resident_active and cache_pool is not None:
                        for expert, first, count in resident_active:
                            self.submit_resident(
                                cache_pool.expert_panels(resident_map[expert]),
                                inputs,
                                order,
                                weights,
                                output,
                                first,
                                count,
                                limit,
                            )

                # 2. Stream remaining non-resident experts + zero-PCIe HBM->HBM warm-start promotion
                for number, (expert, first, count) in enumerate(streamed_active):
                    transfer = number % self.slots
                    pending.pop(number).result()
                    h2d = self.ring.h2d[transfer % dma_streams]
                    with torch.npu.stream(h2d):
                        if self.ring.used[transfer]:
                            h2d.wait_event(self.ring.retired[transfer])
                        self.packed[transfer].copy_(self.host[transfer], non_blocking=True)
                        self.ring.copied[transfer].record(h2d)
                    following = number + self.slots
                    if following < len(streamed_active):
                        stage(following, self.ring.copied[transfer])
                    promote_swap = promo_by_expert.get(expert)
                    self.submit(
                        number,
                        transfer,
                        inputs,
                        order,
                        weights,
                        output,
                        first,
                        count,
                        limit,
                        cache_pool=cache_pool,
                        promote_slot=None if promote_swap is None else promote_swap.dst_slot,
                    )
                    self.ring.used[transfer] = True
            except BaseException:
                wait(tuple(pending.values()))
                if cache_pool is not None and promotions:
                    cache_pool.abort_prefill_promotions(promotions)
                self.synchronize()
                raise
            done = torch.npu.Event()
            done.record(self.compute)
            if cache_pool is not None and promotions:
                cache_pool.commit_prefill_promotions(layer_id, promotions, done, stream=self.compute)
                pub = getattr(cache_pool, "_publication_event", None)
                if pub is not None:
                    done = pub
        return done

    def submit_resident(self, panels, inputs, order, weights, output, first, count, limit):
        raise NotImplementedError("resident cache skip is only implemented for G32 workspace")

    def synchronize(self):
        # Exception/lifetime boundary: drain all users before reusing buffers.
        for stream in (*self.ring.h2d, self.compute):
            stream.synchronize()


class _MXFP4Workspace(_Workspace):
    def __init__(self, ops, tile_rows, ring, *, group_size: int = 1):
        super().__init__(ops, tile_rows, ring, group_size=1)
        self.decode = torch.npu.Stream(device=ops.device)
        self.submit_expert = torch.ops.moe_offload.mxfp4_prefill_expert
        self.used_weight = [False] * 2
        self.ready = [torch.npu.Event() for _ in range(2)]
        self.consumed = [torch.npu.Event() for _ in range(2)]
        self.gu = [
            torch.empty((2 * ops.i, ops.h), dtype=torch.bfloat16, device=ops.device)
            for _ in range(2)
        ]
        self.down = [
            torch.empty((ops.h, ops.i), dtype=torch.bfloat16, device=ops.device)
            for _ in range(2)
        ]
        self.x = torch.empty(
            (tile_rows, ops.h), dtype=torch.bfloat16, device=ops.device
        )
        self.gateup = torch.empty(
            (tile_rows, 2 * ops.i), dtype=torch.bfloat16, device=ops.device
        )
        self.activated = torch.empty(
            (tile_rows, ops.i), dtype=torch.bfloat16, device=ops.device
        )
        self.y = torch.empty_like(self.x)

    def submit(
        self,
        number,
        transfer,
        inputs,
        order,
        weights,
        output,
        first,
        count,
        limit,
        *,
        cache_pool=None,
        promote_slot=None,
    ):
        x, = inputs
        ops = self.ops
        weight = number % 2
        with torch.npu.stream(self.decode):
            self.decode.wait_event(self.ring.copied[transfer])
            if self.used_weight[weight]:
                self.decode.wait_event(self.consumed[weight])
            tensors = (
                self.packed[transfer],
                self.gu[weight],
                self.down[weight],
            )
            ops._launch(
                ops._decode,
                tensors,
                stream=self.decode,
                protect=False,
            )
            self.ring.retired[transfer].record(self.decode)
            self.ready[weight].record(self.decode)
        with torch.npu.stream(self.compute):
            self.compute.wait_event(self.ready[weight])
            self.submit_expert(
                x,
                order,
                weights,
                output,
                self.gu[weight],
                self.down[weight],
                self.x,
                self.gateup,
                self.activated,
                self.y,
                first,
                count,
                limit,
            )
            self.consumed[weight].record(self.compute)
        self.used_weight[weight] = True

    def synchronize(self):
        self.decode.synchronize()
        super().synchronize()

    @property
    def workspace_bytes(self):
        tensors = (
            self.ring.packed
            + self.gu
            + self.down
            + [self.x, self.gateup, self.activated, self.y]
        )
        return sum(t.numel() * t.element_size() for t in tensors)


class _GroupedCoResidencyWorkspace(_Workspace):
    """Unified 1C2V grouped streaming & cache co-residency workspace for G32 and MXFP4."""

    def __init__(self, ops, tile_rows, ring, *, group_size: int = 1, is_mxfp4: bool = False):
        super().__init__(ops, tile_rows, ring, group_size=group_size)
        self.is_mxfp4 = bool(is_mxfp4)
        with torch.npu.stream(self.compute):
            self.execution = ops.allocate(self.packed, tile_rows, group_size=self.group_size)

    def _stage_group(self, engine, experts, slot, copied):
        with torch.npu.device(self.ops.device):
            if copied is not None:
                copied.synchronize()
            eb = self.ops.bytes
            host_slot = self.host[slot]
            export_fn = (
                engine.copy_expert_packed_grouped_npu
                if self.is_mxfp4
                else engine.copy_expert_packed_npu
            )
            for idx, expert in enumerate(experts):
                export_fn(expert, host_slot[idx * eb : (idx + 1) * eb])

    @staticmethod
    def _build_packed_spans(resident_active, streamed_active):
        """Return (spans, res_packed_offsets, str_packed_offsets, is_identity)."""
        spans: list[tuple[int, int]] = []
        cursor = 0

        def _collect(entries):
            nonlocal cursor
            offsets: list[int] = []
            for _expert, first, count in entries:
                offsets.append(cursor)
                cursor += count
                if spans and spans[-1][1] == first:
                    spans[-1] = (spans[-1][0], first + count)
                else:
                    spans.append((first, first + count))
            return offsets

        res_offsets = _collect(resident_active)
        str_offsets = _collect(streamed_active)
        is_identity = len(spans) <= 1 and (not spans or spans[0] == (0, cursor))
        return spans, res_offsets, str_offsets, is_identity

    @torch.inference_mode()
    def execute(
        self,
        engine,
        inputs,
        order,
        weights,
        active,
        output,
        input_ready,
        limit,
        *,
        cache_pool=None,
        layer_id=None,
        resident_map=None,
        promotions=None,
    ):
        from .grouped_prefill_base import build_grouped_tile_plan

        with torch.npu.device(self.ops.device):
            resident_map = resident_map or {}
            promotions = promotions or []
            promo_by_expert = {swap.incoming[1]: swap for swap in promotions}

            resident_active = [entry for entry in active if entry[0] in resident_map]
            streamed_active = [entry for entry in active if entry[0] not in resident_map]

            gsize = self.group_size
            streamed_groups = [
                streamed_active[i : i + gsize]
                for i in range(0, len(streamed_active), gsize)
            ]
            pending = {}

            def stage_group(group_idx, copied):
                slot = group_idx % self.slots
                experts = tuple(entry[0] for entry in streamed_groups[group_idx])
                pending[group_idx] = self.ring.producer.submit(
                    self._stage_group, engine, experts, slot, copied
                )

            dma_streams = len(self.ring.h2d) if len(streamed_groups) >= 2 * self.slots else 1
            try:
                # Start CPU staging of the first ring_slots super-slots BEFORE preparing/
                # executing resident NPU experts so CPU staging overlaps NPU compute.
                for group_idx in range(min(self.slots, len(streamed_groups))):
                    stage_group(
                        group_idx,
                        self.ring.copied[group_idx] if self.ring.used[group_idx] else None,
                    )

                self.compute.wait_event(input_ready)
                if cache_pool is not None and getattr(cache_pool, "_publication_event", None) is not None:
                    self.compute.wait_event(cache_pool._publication_event)

                act_inputs = None
                packed_order = order
                packed_tokens = None
                packed_scales = None
                packed_weights = None
                group_tile_plans = []
                group_meta_views = []

                with torch.npu.stream(self.compute):
                    for t in (*inputs, order, weights, output):
                        t.record_stream(self.compute)
                    output.zero_()
                    if active:
                        live = sum(count for _, _, count in active)
                        spans, res_offsets, str_packed_offsets, is_identity = (
                            self._build_packed_spans(resident_active, streamed_active)
                        )
                        if not is_identity:
                            packed_order = torch.empty_like(order)
                            packed_order[:live].copy_(
                                torch.cat([order[s:e] for s, e in spans])
                            )
                        live_order = packed_order[:live]
                        topk = weights.shape[1]
                        packed_tokens = live_order // topk
                        if self.is_mxfp4:
                            # Cast once per layer (1x M*H) instead of per-expert (topk*M*H) and gather bitwise 16-bit rows.
                            act_inputs = inputs[0].to(torch.float16).view(torch.bfloat16)
                            packed_scales = None
                        else:
                            qx, scales = inputs
                            act_inputs = qx.view(torch.bfloat16)
                            packed_scales = scales.index_select(0, packed_tokens)
                        need_batched_scatter = (len(resident_active) > 1) or (
                            gsize > 1 and len(streamed_active) > 1
                        )
                        if need_batched_scatter:
                            packed_weights = weights.reshape(-1).index_select(0, live_order)

                        # Build all tile plans on CPU and upload ALL layer metadata in ONE H2D copy.
                        tile_cap = self.execution.tile
                        res_tile_plan = []
                        if resident_active and cache_pool is not None:
                            res_entries = [
                                (resident_map[expert], pf, count)
                                for (expert, _, count), pf in zip(resident_active, res_offsets)
                            ]
                            res_tile_plan = build_grouped_tile_plan(res_entries, tile_cap)

                        str_cursor = 0
                        for group in streamed_groups:
                            g_count = len(group)
                            group_offsets = str_packed_offsets[str_cursor : str_cursor + g_count]
                            str_cursor += g_count
                            group_entries = [
                                (local_idx, pf, count)
                                for local_idx, ((_expert, _, count), pf) in enumerate(
                                    zip(group, group_offsets)
                                )
                            ]
                            group_tile_plans.append(
                                (g_count, build_grouped_tile_plan(group_entries, tile_cap))
                            )

                        dev_meta_buf, res_meta_slices, group_meta_views = (
                            self.execution.prepare_layer_metadata(
                                res_tile_plan, group_tile_plans, self.compute
                            )
                        )

                        # 1. Zero-PCIe resident skip: execute directly from UnifiedG32ExpertPool
                        # in batched grouped GEMM tiles (no weight copy, no PCIe).
                        if res_tile_plan and cache_pool is not None:
                            self.execution.run_resident_plan(
                                cache_pool.weights,
                                res_tile_plan,
                                dev_meta_buf,
                                res_meta_slices,
                                act_inputs,
                                packed_order,
                                packed_tokens,
                                packed_scales,
                                packed_weights,
                                weights,
                                output,
                            )

                # 2. Stream non-resident super-slots + zero-PCIe HBM->HBM warm-start promotion
                eb = self.ops.bytes
                for group_idx, group in enumerate(streamed_groups):
                    transfer = group_idx % self.slots
                    g_count, tile_plan = group_tile_plans[group_idx]
                    nbytes = g_count * eb

                    pending.pop(group_idx).result()
                    h2d = self.ring.h2d[transfer % dma_streams]
                    with torch.npu.stream(h2d):
                        if self.ring.used[transfer]:
                            h2d.wait_event(self.ring.retired[transfer])
                        self.packed[transfer][:nbytes].copy_(
                            self.host[transfer][:nbytes], non_blocking=True
                        )
                        self.ring.copied[transfer].record(h2d)

                    following = group_idx + self.slots
                    if following < len(streamed_groups):
                        stage_group(following, self.ring.copied[transfer])

                    with torch.npu.stream(self.compute):
                        self.compute.wait_event(self.ring.copied[transfer])
                        self.execution.run_super_slot_plan(
                            transfer,
                            g_count,
                            tile_plan,
                            group_meta_views[group_idx],
                            act_inputs,
                            packed_order,
                            packed_tokens,
                            packed_scales,
                            packed_weights,
                            weights,
                            output,
                        )
                        # On-device HBM->HBM warm-start promotion (1.6 TB/s, zero extra PCIe)
                        if cache_pool is not None and promo_by_expert:
                            for local_idx, (expert, _, _) in enumerate(group):
                                promote_swap = promo_by_expert.get(expert)
                                if promote_swap is not None:
                                    cache_pool.copy_slot_from_device_packed(
                                        promote_swap.dst_slot,
                                        self.packed[transfer][
                                            local_idx * eb : (local_idx + 1) * eb
                                        ],
                                        stream=self.compute,
                                    )
                        self.ring.retired[transfer].record(self.compute)
                    self.ring.used[transfer] = True
            except BaseException:
                wait(tuple(pending.values()))
                if cache_pool is not None and promotions:
                    cache_pool.abort_prefill_promotions(promotions)
                self.synchronize()
                raise
            done = torch.npu.Event()
            done.record(self.compute)
            if cache_pool is not None and promotions:
                cache_pool.commit_prefill_promotions(layer_id, promotions, done, stream=self.compute)
                pub = getattr(cache_pool, "_publication_event", None)
                if pub is not None:
                    done = pub
        return done

    @property
    def workspace_bytes(self):
        return self.slots * self.ring.capacity + self.execution.workspace_bytes


_rings = {}
_workspaces = {}
_workspace_lock = Lock()


class StreamedMoE:
    def __init__(
        self,
        engine,
        hidden,
        intermediate,
        experts,
        *,
        device="npu:0",
        tile_rows=1024,
        slots=8,
        limit=10.0,
        mid_hadamard: int | None = None,
        library_dir=None,
        numa_node=None,
        topk=None,
        cache_pool=None,
        layer_id=None,
        prefill_warmstart=True,
    ):
        self.engine, self.experts, self.limit = engine, experts, float(limit)
        self.cache_pool = cache_pool
        self.layer_id = layer_id
        self.prefill_warmstart = bool(prefill_warmstart)
        self.total_resident_skips = 0
        self.total_streamed_experts = 0
        self.total_promoted_experts = 0
        self.total_pcie_bytes_saved = 0

        weight_format = engine.weight_format()
        self.weight_format = weight_format
        if weight_format == "quarot_g32":
            engine_mid_h = int(engine.mid_hadamard()) if hasattr(engine, "mid_hadamard") else 32
            self.mid_hadamard = engine_mid_h if mid_hadamard is None else int(mid_hadamard)
            if self.mid_hadamard not in (32, 128):
                raise ValueError(f"G32 mid_hadamard must be 32 or 128, got {self.mid_hadamard}")
            if hasattr(engine, "mid_hadamard") and self.mid_hadamard != engine_mid_h:
                raise ValueError(
                    f"StreamedMoE mid_hadamard={self.mid_hadamard} conflicts with CPU engine mid_hadamard={engine_mid_h}"
                )
        else:
            self.mid_hadamard = 32
        abi = {"mxfp4": 4, "quarot_g32": 1}[weight_format]
        if engine.packed_npu_abi() != abi:
            raise RuntimeError("incompatible CPU NPU-export ABI; rebuild nanovllm_ext")
        device = npu_device(device)
        use_mxfp4_grouped = (
            weight_format == "mxfp4"
            and cache_pool is not None
            and hasattr(engine, "copy_expert_packed_grouped_npu")
        )
        self._use_mxfp4_grouped = use_mxfp4_grouped
        self._supports_coresidency = (weight_format == "quarot_g32") or use_mxfp4_grouped

        layout = (
            tuple(engine.grouped_packed_layout())
            if use_mxfp4_grouped
            else tuple(engine.packed_layout())
        )
        numa_node = prefill_numa_node(device, numa_node)
        if tile_rows < 1 or tile_rows % 8:
            raise ValueError("tile rows must align to 8")

        expert_bytes = sum(layout) if self._supports_coresidency else 0
        group_size = _resolve_expert_group_size(
            "quarot_g32" if self._supports_coresidency else weight_format,
            expert_bytes,
            experts,
        )
        eff_tile_rows = _resolve_batch_tile_rows(
            "quarot_g32" if self._supports_coresidency else weight_format,
            tile_rows,
            hidden,
            intermediate,
        )
        ring_slots = slots if group_size == 1 else max(2, min(int(slots), _MAX_GROUPED_RING_SLOTS))

        key = (
            str(torch.device(device)),
            "mxfp4_grouped" if use_mxfp4_grouped else weight_format,
            hidden,
            intermediate,
            layout,
            eff_tile_rows,
            ring_slots,
            group_size,
            str(library_dir),
            numa_node,
            self.limit if self._supports_coresidency else None,
            self.mid_hadamard if weight_format == "quarot_g32" else None,
        )
        with _workspace_lock:
            if key not in _workspaces:
                if use_mxfp4_grouped:
                    from .mxfp4_grouped_prefill import MXFP4GroupedPrefillOps

                    ops = MXFP4GroupedPrefillOps(
                        hidden,
                        intermediate,
                        device=device,
                        limit=self.limit,
                        library_dir=library_dir,
                    )
                    workspace_factory = lambda o, t, r, g: _GroupedCoResidencyWorkspace(
                        o, t, r, group_size=g, is_mxfp4=True
                    )
                elif weight_format == "mxfp4":
                    ops = MXFP4PrefillOps(layout, hidden, intermediate, device=device, library_dir=library_dir)
                    workspace_factory = lambda o, t, r, g: _MXFP4Workspace(o, t, r, group_size=g)
                else:
                    from .quarot_prefill import G32PrefillOps

                    ops = G32PrefillOps(
                        layout,
                        hidden,
                        intermediate,
                        device=device,
                        limit=self.limit,
                        mid_hadamard=self.mid_hadamard,
                        library_dir=library_dir,
                    )
                    workspace_factory = lambda o, t, r, g: _GroupedCoResidencyWorkspace(
                        o, t, r, group_size=g, is_mxfp4=False
                    )
                # Share one ring across matching target/draft formats at the same geometry
                # whenever the existing ring's slot capacity covers this workspace's slot.
                needed_capacity = max(
                    3 * hidden * intermediate * 17 // 32,
                    ops.bytes * group_size,
                )
                ring_group_key = (str(device), hidden, intermediate, ring_slots, numa_node)
                ring = _rings.get(ring_group_key)
                if ring is None:
                    ring = _TransferRing(device, needed_capacity, ring_slots, numa_node)
                    _rings[ring_group_key] = ring
                elif ring.capacity < needed_capacity:
                    sized_key = (str(device), needed_capacity, ring_slots, numa_node)
                    ring = _rings.get(sized_key)
                    if ring is None:
                        ring = _TransferRing(device, needed_capacity, ring_slots, numa_node)
                        _rings[sized_key] = ring
                workspace = workspace_factory(ops, eff_tile_rows, ring, group_size)
                _workspaces[key] = workspace
            self.workspace = _workspaces[key]
            if topk is not None and topk not in self.workspace.prepared_topk:
                ops = self.workspace.ops
                prepare = ops.library.precompile_mxfp4_prefill
                prepare("scatter_fp16" if use_mxfp4_grouped else "scatter", ops.cores, 0, 0, [], hidden, topk)
                gather_width = hidden if weight_format == "mxfp4" else hidden // 2
                prepare("gather", ops.cores, 0, 0, [], gather_width, topk)
                if weight_format == "mxfp4" and not use_mxfp4_grouped:
                    prepare("activate", ops.cores, 0, 0, [], intermediate, 0)
                self.workspace.prepared_topk.add(topk)
        self.device = self.workspace.ops.device

    def attach_cache_pool(self, cache_pool, layer_id: int, *, prefill_warmstart: bool = True) -> None:
        self.cache_pool = cache_pool
        self.layer_id = int(layer_id)
        self.prefill_warmstart = bool(prefill_warmstart)

    @torch.inference_mode()
    def start(self, x, ids, weights, *, routing_plan=None, quantized_input=None):
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError(
                "streamed prefill is eager-only; decode/verify use the hybrid/CPU Graph path"
            )
        ops = self.workspace.ops
        ops._check(x, torch.bfloat16, name="activation")
        if x.ndim != 2 or x.shape[1] != ops.h:
            raise ValueError("prefill activation must be BF16 [M,H]")
        ops._check(ids, torch.int32, name="expert ids")
        ops._check(weights, torch.float32, ids.shape, "route weights")
        if ids.ndim != 2 or ids.shape[0] != x.shape[0] or ids.shape[1] < 1:
            raise ValueError("route ids/weights must be [M,topk]")
        if routing_plan is not None:
            if (
                routing_plan.ids.data_ptr() != ids.data_ptr()
                or routing_plan.weights.data_ptr() != weights.data_ptr()
            ):
                raise ValueError("routing plan does not belong to these IDs/weights")
            ops._check(
                routing_plan.counts, torch.int32, (self.experts,), "expert counts"
            )
            ops._check(
                routing_plan.offsets, torch.int32, (self.experts + 1,), "expert offsets"
            )
            ops._check(
                routing_plan.order,
                torch.int32,
                (ids.numel(),),
                "expert route indices",
            )
            summary = routing_plan.counts.cpu().tolist()
            order = routing_plan.order
        else:
            invalid = ((ids < -1) | (ids >= self.experts)).any()
            invalid_weight = ((~torch.isfinite(weights)) & (ids >= 0)).any()
            plan = self.workspace.router.bucket(ids, weights, 0, self.experts)
            summary = (
                torch.cat(
                    (
                        plan.counts,
                        invalid.reshape(1).int(),
                        invalid_weight.reshape(1).int(),
                    )
                )
                .cpu()
                .tolist()
            )
            if summary[-2] or summary[-1]:
                raise ValueError("invalid routed expert id/weight")
            order = plan.order
            summary = summary[:-2]
        active, offset = [], 0
        for expert, count in enumerate(summary):
            if count:
                active.append((expert, offset, count))
            offset += count

        resident_map = {}
        promotions = []
        if (
            self._supports_coresidency
            and self.cache_pool is not None
            and self.layer_id is not None
            and active
        ):
            resident_map, promotions = self.cache_pool.plan_prefill_coresidency(
                self.layer_id,
                active,
                total_routes=offset,
                warmstart=self.prefill_warmstart,
            )

        resident_skips = len(resident_map)
        streamed_count = len(active) - resident_skips
        promoted_count = len(promotions)
        saved_bytes = resident_skips * ops.bytes
        self.total_resident_skips += resident_skips
        self.total_streamed_experts += streamed_count
        self.total_promoted_experts += promoted_count
        self.total_pcie_bytes_saved += saved_bytes

        logger.debug(
            "streaming %s prefill: tokens=%d active=%d resident_skip=%d streamed=%d promoted=%d pcie_saved=%dB",
            self.weight_format,
            x.shape[0],
            len(active),
            resident_skips,
            streamed_count,
            promoted_count,
            saved_bytes,
        )
        output = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        inputs = (x,)
        if self.weight_format == "quarot_g32" and active and quantized_input is None:
            from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.h32_quant import h32_quant
            quantized_input = h32_quant(x, False)
        if self.weight_format == "quarot_g32" and quantized_input is not None:
            qx, scales = quantized_input
            ops._check(qx, torch.int8, x.shape, "H32 activation codes")
            ops._check(scales, torch.float32, (x.shape[0],), "H32 token scales")
            inputs = qx, scales
        input_ready = torch.npu.Event()
        input_ready.record(torch.npu.current_stream(x.device))
        future = self.workspace.ring.executor.submit(
            self.workspace.execute,
            self.engine,
            inputs,
            order,
            weights,
            active,
            output,
            input_ready,
            self.limit,
            cache_pool=self.cache_pool if self._supports_coresidency else None,
            layer_id=self.layer_id,
            resident_map=resident_map,
            promotions=promotions,
        )
        return PrefillTicket(
            future,
            output,
            x.dtype,
            quantized_input,
            resident_skips=resident_skips,
            streamed_experts=streamed_count,
            promoted_experts=promoted_count,
            pcie_bytes_saved=saved_bytes,
        )

    def finish(self, ticket):
        done = ticket.future.result()
        torch.npu.current_stream(self.device).wait_event(done)
        return ticket.output.to(ticket.dtype)

    def __call__(self, x, ids, weights):
        return self.finish(self.start(x, ids, weights))


# Existing MXFP4 callers use the same queue and default format.
StreamedMXFP4MoE = StreamedMoE
