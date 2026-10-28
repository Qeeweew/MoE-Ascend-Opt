"""Bounded pinned/H2D/AIV/Cube pipeline, shared across all model layers.

Host data is always compressed. CPU NUMA workers repack only active experts;
activations, routing permutation, intermediate values and FP32 sums stay NPU.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from threading import Lock

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.ops.mxfp4_prefill import MXFP4PrefillOps
from deepseek_v4_1_kernels.runtime.native import npu_device
from deepseek_v4_1_kernels.runtime.numa_pinned import (
    NumaPinnedBuffer,
    node_cpus,
    prefill_numa_node,
)


@dataclass
class PrefillTicket:
    future: object
    output: torch.Tensor
    dtype: torch.dtype


class _Workspace:
    def __init__(self, ops, tile_rows, slots, numa_node):
        if tile_rows < 1 or tile_rows % 8 or slots < 2:
            raise ValueError(
                "tile rows must align to 8 and at least two transfer slots are required"
            )
        self.ops, self.tile_rows, self.slots = ops, tile_rows, slots
        self.h2d = torch.npu.Stream(device=ops.device)
        self.decode = torch.npu.Stream(device=ops.device)
        self.compute = torch.npu.Stream(device=ops.device)
        self.submit_expert = torch.ops.dsv41.mxfp4_prefill_expert
        self.numa_node = numa_node
        self.host_owners = []
        try:
            for _ in range(slots):
                self.host_owners.append(
                    NumaPinnedBuffer(ops.bytes, numa_node, device=ops.device)
                )
        except BaseException:
            for owner in self.host_owners:
                owner.close()
            raise
        self.host = [owner.tensor for owner in self.host_owners]
        self.packed = [
            torch.empty(ops.bytes, dtype=torch.uint8, device=ops.device)
            for _ in range(slots)
        ]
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
        self.copied = [torch.npu.Event() for _ in range(slots)]
        self.decoded = [torch.npu.Event() for _ in range(slots)]
        self.ready = [torch.npu.Event() for _ in range(2)]
        self.consumed = [torch.npu.Event() for _ in range(2)]
        self.used_transfer = [False] * slots
        self.used_weight = [False] * 2
        # Transfer lookahead is independent of the two expanded weight buffers.
        # Keep enough compressed payloads in flight to hide CPU staging behind
        # H2D/decode/compute; otherwise the producer waits on every third DMA.
        # Restrict only these two coordinators. The existing 4x20 compute
        # workers keep their own NUMA bindings, and caller affinity is respected.
        self.cpu_affinity = node_cpus(numa_node) & os.sched_getaffinity(0)
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="mxfp4-prefill", initializer=self._bind
        )
        self.producer = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="mxfp4-weights", initializer=self._bind
        )

    def _bind(self):
        if self.cpu_affinity:
            os.sched_setaffinity(0, self.cpu_affinity)

    def _stage(self, engine, expert, slot, retired):
        with torch.npu.device(self.ops.device):
            if retired is not None:
                retired.synchronize()
            # Copies use the existing 4x20 NUMA workers. This coordinator does
            # not add compute workers and never expands the packed payload.
            engine.copy_expert_packed_npu(expert, self.host[slot])

    @torch.inference_mode()
    def execute(self, engine, x, order, weights, active, output, input_ready, limit):
        ops = self.ops
        with torch.npu.device(ops.device):
            self.compute.wait_event(input_ready)
            with torch.npu.stream(self.compute):
                output.zero_()
                for t in (x, order, weights, output):
                    t.record_stream(self.compute)
            pending = {}
            try:
                for number in range(min(self.slots, len(active))):
                    retired = (
                        self.copied[number] if self.used_transfer[number] else None
                    )
                    pending[number] = self.producer.submit(
                        self._stage, engine, active[number][0], number, retired
                    )
                for number, (expert, first, count) in enumerate(active):
                    transfer, weight = number % self.slots, number % 2
                    pending.pop(number).result()
                    with torch.npu.stream(self.h2d):
                        if self.used_transfer[transfer]:
                            self.h2d.wait_event(self.decoded[transfer])
                        self.packed[transfer].copy_(
                            self.host[transfer], non_blocking=True
                        )
                        self.copied[transfer].record(self.h2d)
                    following = number + self.slots
                    if following < len(active):
                        pending[following] = self.producer.submit(
                            self._stage,
                            engine,
                            active[following][0],
                            transfer,
                            self.copied[transfer],
                        )
                    with torch.npu.stream(self.decode):
                        self.decode.wait_event(self.copied[transfer])
                        if self.used_weight[weight]:
                            self.decode.wait_event(self.consumed[weight])
                        # Fixed workspace addresses need no repeated validation
                        # or allocator bookkeeping; caller tensors are protected above.
                        tensors = (
                            self.packed[transfer],
                            self.gu[weight],
                            self.down[weight],
                            ops.metadata,
                        )
                        ops._launch(
                            ops._decode,
                            tensors,
                            ops.segments,
                            stream=self.decode,
                            protect=False,
                        )
                        self.decoded[transfer].record(self.decode)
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
                            ops.cores,
                        )
                        self.consumed[weight].record(self.compute)
                    self.used_transfer[transfer] = self.used_weight[weight] = True
            finally:
                # No producer may still write pinned memory after an error.
                wait(tuple(pending.values()))
            done = torch.npu.Event()
            done.record(self.compute)
        return done

    def synchronize(self):
        # Exception/lifetime boundary: drain all users before reusing buffers.
        for stream in (self.h2d, self.decode, self.compute):
            stream.synchronize()

    @property
    def workspace_bytes(self):
        tensors = (
            self.packed
            + self.gu
            + self.down
            + [self.x, self.gateup, self.activated, self.y]
        )
        return sum(t.numel() * t.element_size() for t in tensors)


_workspaces = {}
_workspace_lock = Lock()


class StreamedMXFP4MoE:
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
        library_dir=None,
        numa_node=None,
    ):
        self.engine, self.experts, self.limit = engine, experts, float(limit)
        if engine.packed_npu_abi() != 3:
            raise RuntimeError("incompatible CPU NPU-export ABI; rebuild nanovllm_ext")
        device = npu_device(device)
        layout = tuple(engine.packed_layout())
        numa_node = prefill_numa_node(device, numa_node)
        key = (
            str(torch.device(device)),
            hidden,
            intermediate,
            layout,
            tile_rows,
            slots,
            str(library_dir),
            numa_node,
        )
        with _workspace_lock:
            if key not in _workspaces:
                ops = MXFP4PrefillOps(
                    layout, hidden, intermediate, device=device, library_dir=library_dir
                )
                _workspaces[key] = _Workspace(ops, tile_rows, slots, numa_node)
            self.workspace = _workspaces[key]
        self.device = self.workspace.ops.device

    @torch.inference_mode()
    def start(self, x, ids, weights, *, routing_plan=None):
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError(
                "streamed prefill is eager-only; decode/verify use the existing CPU Graph path"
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
                routing_plan.offsets, torch.int64, (self.experts + 1,), "expert offsets"
            )
            ops._check(
                routing_plan.order,
                torch.int64,
                (ids.numel(),),
                "expert route indices",
            )
            # Native routing constructs valid IDs and normalized finite weights.
            # Only the small counts vector crosses to the weight producer.
            summary = routing_plan.counts.cpu().tolist()
            order = routing_plan.order
            active, offset = [], 0
            for expert, count in enumerate(summary):
                if count:
                    active.append((expert, offset, count))
                offset += count
        else:
            flat = ids.flatten()
            invalid = ((flat < -1) | (flat >= self.experts)).any()
            invalid_weight = ((~torch.isfinite(weights)) & (ids >= 0)).any()
            counts = torch.zeros(self.experts + 2, dtype=torch.int32, device=x.device)
            counts.scatter_add_(
                0, (flat.long() + 1).clamp_(0, self.experts + 1), torch.ones_like(flat)
            )
            # Explicit IDs/weights remain accepted by the standalone MoE API.
            _, order = torch.sort(flat, stable=True)
            summary = (
                torch.cat(
                    (counts, invalid.reshape(1).int(), invalid_weight.reshape(1).int())
                )
                .cpu()
                .tolist()
            )
            if summary[-2] or summary[-1]:
                raise ValueError("invalid MXFP4 route id/weight")
            active, offset = [], summary[0]
            for expert, count in enumerate(summary[1 : self.experts + 1]):
                if count:
                    active.append((expert, offset, count))
                offset += count
        output = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        input_ready = torch.npu.Event()
        input_ready.record(torch.npu.current_stream(x.device))
        future = self.workspace.executor.submit(
            self.workspace.execute,
            self.engine,
            x,
            order,
            weights,
            active,
            output,
            input_ready,
            self.limit,
        )
        return PrefillTicket(future, output, x.dtype)

    def finish(self, ticket):
        try:
            done = ticket.future.result()
        except BaseException:
            self.workspace.synchronize()
            raise
        torch.npu.current_stream(self.device).wait_event(done)
        return ticket.output.to(ticket.dtype)

    def __call__(self, x, ids, weights):
        return self.finish(self.start(x, ids, weights))
