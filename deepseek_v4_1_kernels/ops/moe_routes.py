"""BF16 model boundary around FP16 expert-major activations, without FP32 GM."""

from __future__ import annotations

import torch

from deepseek_v4_1_kernels.runtime.native import (
    NativeOperator,
    load_library,
)


class MoERoutes(NativeOperator):
    def __init__(self, *, device="npu:0"):
        super().__init__(device)
        self.library = load_library()

    def bind_tile_plans(
        self, metadata, capacity, n, configs, *, compact=True, split_m=0
    ):
        plans = torch.classes.dsv41.RouteTilePlans(
            metadata,
            capacity,
            n,
            [v for config in configs for v in config],
            compact,
            split_m,
        )
        return tuple(plans.views()), plans.prepare

    def partition(self, routing, first, experts, *, out=None):
        from deepseek_v4_1_kernels.ops.router import GroupedRouting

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
        self.library.route_partition(
            routing.ids,
            routing.offsets,
            routing.order,
            out.ids,
            out.counts,
            out.offsets,
            out.order,
            out.metadata,
            first,
        )
        return out

    def gather(self, x, routing, *, out=None, inverse=None):
        """Gather valid expert rows; out capacity must cover metadata[1].

        An eager EP caller may use its exact local count. Inverse always covers
        all original route slots, including high slot IDs in a compact plan.
        """
        rows, topk = routing.ids.shape
        out = (
            x.new_empty((rows * topk, x.shape[1]), dtype=torch.float16)
            if out is None
            else out
        )
        inverse = routing.order.new_empty(rows * topk) if inverse is None else inverse
        self.library.route_gather(
            x, routing.order, routing.metadata, out, inverse, topk
        )
        return out, inverse

    def combine(self, values, inverse, routing, *, out=None):
        """Reduce local routes; every nonnegative id needs a valid inverse row."""
        out = (
            values.new_empty(
                (routing.ids.shape[0], values.shape[1]), dtype=torch.bfloat16
            )
            if out is None
            else out
        )
        self.library.route_combine(values, inverse, routing.ids, routing.weights, out)
        return out
