"""BF16 model boundary around FP16 expert-major activations, without FP32 GM."""

from __future__ import annotations

import torch

from deepseek_v4_1_kernels.runtime.native import (
    NativeOperator,
    load_library,
    record_inputs,
    require_disjoint,
)


class MXFP4Routes(NativeOperator):
    def __init__(self, *, device="npu:0"):
        super().__init__(device)
        self.library = load_library()

    def bind_tile_plans(
        self, metadata, capacity, n, configs, *, compact=True, split_m=0
    ):
        """Prepare GEMM tile streams from compact metadata or GroupList."""
        self._check(metadata, torch.int64, name="metadata")
        if (
            metadata.ndim != 1
            or capacity < 0
            or split_m not in (0, 128)
            or compact
            and (metadata.numel() < 8 or metadata.numel() % 4)
            or not compact
            and metadata.numel() == 0
        ):
            raise ValueError("valid grouped routing, capacity and threshold required")
        experts = metadata.numel() // 4 - 1 if compact else metadata.numel()
        sizes, config, offset = [], [], 0
        for bm, bn, lower, upper, mode in configs:
            if (
                bm not in (16, 32, 64, 128, 256)
                or bn not in (64, 128, 256)
                or n <= 0
                or n % bn
                or lower < 1
                or upper < lower
                or mode not in (0, 1, 2, 3, 4, 5)
                or mode >= 3
                and not split_m
                or (capacity * (bm + 1) + bm) * (n // bn) >= 2**63
            ):
                raise ValueError("invalid task plan geometry")
            size = 4 + 4 * ((capacity + bm - 1) // bm + experts) * (n // bn)
            sizes.append((offset, size))
            config.extend((bm, bn, lower, upper, mode, offset))
            offset += size
        if not configs or len(configs) > 32:
            raise ValueError("one or two plans for each supported Cube BM required")
        storage = metadata.new_empty(offset)
        views = tuple(storage[start : start + size] for start, size in sizes)

        def prepare():
            record_inputs(
                self,
                (metadata, storage),
                torch.npu.current_stream(self.device),
                attribute="_plans_last",
            )
            self.library.route_tile_plans(
                self.cores, metadata, storage, n, config, compact, split_m
            )

        return views, prepare

    def partition(self, routing, first, experts, *, out=None):
        """Keep a contiguous EP shard, preserving original global router weights.

        Buffers have the global route capacity and stable addresses; only the
        prefix described by local metadata is consumed. Nonlocal ids become -1.
        This is an all-gather/partial-sum EP plan, with no sparse all-to-all.
        """
        from deepseek_v4_1_kernels.ops.router import GroupedRouting

        global_experts = routing.counts.numel()
        if (
            type(first) is not int
            or type(experts) is not int
            or first < 0
            or experts <= 0
            or first + experts > global_experts
        ):
            raise ValueError("invalid contiguous EP expert range")
        self._check(routing.ids, torch.int32, name="ids")
        if routing.ids.ndim != 2:
            raise ValueError("EP partition requires token/top-k ids")
        capacity = routing.ids.numel()
        self._check(routing.weights, torch.float32, routing.ids.shape, "weights")
        self._check(routing.offsets, torch.int64, (global_experts + 1,), "offsets")
        self._check(routing.order, torch.int64, (capacity,), "order")
        if out is None:
            out = GroupedRouting(
                torch.empty_like(routing.ids),
                routing.weights,
                routing.counts.new_empty(experts),
                routing.offsets.new_empty(experts + 1),
                torch.empty_like(routing.order),
                routing.metadata.new_empty(4 * (experts + 1)),
            )
        if out.weights.data_ptr() != routing.weights.data_ptr():
            raise ValueError("EP partition must retain global routing weights")
        for value, dtype, shape, name in (
            (out.ids, torch.int32, routing.ids.shape, "local ids"),
            (out.counts, torch.int32, (experts,), "local counts"),
            (out.offsets, torch.int64, (experts + 1,), "local offsets"),
            (out.order, torch.int64, (capacity,), "local order"),
            (out.metadata, torch.int64, (4 * (experts + 1),), "local metadata"),
        ):
            self._check(value, dtype, shape, name)
        outputs = (out.ids, out.counts, out.offsets, out.order, out.metadata)
        require_disjoint(outputs, routing)
        args = (routing.ids, routing.offsets, routing.order, *outputs)
        record_inputs(
            self,
            args,
            torch.npu.current_stream(self.device),
            attribute="_partition_last",
        )
        self.library.route_partition(self.cores, *args, first)
        return out

    def gather(self, x, routing, *, out=None, inverse=None):
        self._check(x, torch.bfloat16, name="input")
        if x.ndim != 2 or routing.ids.ndim != 2 or routing.ids.shape[0] != x.shape[0]:
            raise ValueError("route gather requires matching token rows")
        m, h = x.shape
        k = routing.ids.shape[1]
        self._check(routing.order, torch.int64, (m * k,), "order")
        self._check(routing.metadata, torch.int64, name="metadata")
        sorted_x = (
            torch.empty((m * k, h), dtype=torch.float16, device=self.device)
            if out is None
            else out
        )
        inverse = (
            torch.empty((m * k,), dtype=torch.int64, device=self.device)
            if inverse is None
            else inverse
        )
        self._check(sorted_x, torch.float16, (m * k, h), "sorted input")
        self._check(inverse, torch.int64, (m * k,), "inverse")
        require_disjoint((sorted_x, inverse), (x, routing.order, routing.metadata))
        args = (x, routing.order, routing.metadata, sorted_x, inverse)
        record_inputs(
            self, args, torch.npu.current_stream(self.device), attribute="_gather_last"
        )
        if m:
            self.library.route_gather(self.cores, *args, k)
        return sorted_x, inverse

    def combine(self, values, inverse, routing, *, out=None):
        m, k = routing.ids.shape
        if values.ndim != 2 or values.shape[0] != m * k:
            raise ValueError("route combine requires full FP16 route capacity")
        h = values.shape[1]
        self._check(values, torch.float16, (m * k, h), "values")
        self._check(inverse, torch.int64, (m * k,), "inverse")
        self._check(routing.ids, torch.int32, (m, k), "ids")
        self._check(routing.weights, torch.float32, (m, k), "weights")
        if out is None:
            out = torch.empty((m, h), dtype=torch.bfloat16, device=self.device)
        self._check(out, torch.bfloat16, (m, h), "output")
        args = (values, inverse, routing.ids, routing.weights, out)
        require_disjoint((out,), args[:-1])
        record_inputs(
            self, args, torch.npu.current_stream(self.device), attribute="_combine_last"
        )
        if m:
            self.library.route_combine(self.cores, *args)
        return out
