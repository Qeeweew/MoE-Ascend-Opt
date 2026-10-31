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
