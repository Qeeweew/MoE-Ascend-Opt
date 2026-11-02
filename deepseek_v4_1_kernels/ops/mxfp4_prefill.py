"""910B MXFP4 streaming decode and bounded routed-expert primitives.

CPU workers stage compact 8x1024 signed-rank tiles and uint8(E8M0-1) scales into a
bounded pinned ring. Payload size is unchanged; no second host model copy.
"""

from __future__ import annotations

import math

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.paths import native_library_path
from deepseek_v4_1_kernels.runtime.native import (
    NativeOperator,
    load_library,
    record_inputs,
    require_disjoint,
)


class MXFP4PrefillOps(NativeOperator):
    def __init__(
        self, layout, hidden, intermediate, *, device="npu:0", library_dir=None
    ):
        super().__init__(device)
        if hidden <= 0 or hidden % 256 or intermediate <= 0 or intermediate % 32:
            raise ValueError("MXFP4 prefill requires H%256=0 and I%32=0")
        self.h, self.i = hidden, intermediate
        entries = torch.tensor(layout, dtype=torch.int64).reshape(-1, 7)
        expected = 0
        coverage = [[], []]
        for n, k, vo, so, dest, base, stride in entries.tolist():
            if (
                n <= 0
                or n % 8
                or k <= 0
                or k % 32
                or vo != expected
                or so != vo + n * k // 2
            ):
                raise ValueError("invalid packed expert projection layout")
            if dest not in (0, 1) or stride != (hidden if dest == 0 else intermediate):
                raise ValueError("invalid expert output layout")
            size = 2 * intermediate * hidden if dest == 0 else hidden * intermediate
            if base < 0 or base + (n - 1) * stride + k > size:
                raise ValueError("expert decode output exceeds destination")
            if dest == 0:
                if k != hidden or base % hidden:
                    raise ValueError("gate/up requires complete output rows")
                coverage[0].append((base // hidden, base // hidden + n))
            else:
                if n != hidden or base >= intermediate:
                    raise ValueError("down requires complete output column shards")
                coverage[1].append((base, base + k))
            expected = so + n * k // 32
        if not expected:
            raise ValueError("empty expert layout")
        for spans, total in zip(coverage, (2 * intermediate, intermediate)):
            cursor = 0
            for start, stop in sorted(spans):
                if start != cursor:
                    raise ValueError("expert output shards overlap or leave gaps")
                cursor = stop
            if cursor != total:
                raise ValueError("expert output shards do not cover all weights")
        self.bytes = expected
        self.segments = entries.shape[0]
        self.metadata = entries.to(self.device)
        self.library = load_library(native_library_path(directory=library_dir))
        abi = getattr(self.library, "mxfp4_packed_abi", None)
        if abi is None or abi() != 4:
            raise RuntimeError(
                "incompatible MXFP4 packed ABI; rebuild native mxfp4_prefill"
            )
        for name in ("decode", "gather", "scatter", "activate"):
            setattr(self, "_" + name, getattr(self.library, f"mxfp4_{name}"))

    def _launch(self, function, tensors, *scalars, stream=None, protect=True):
        stream = torch.npu.current_stream(self.device) if stream is None else stream
        if protect:
            record_inputs(self, tensors, stream)
        # The extension flushes Torch producers before each native launch.
        function(
            self.cores,
            *tensors,
            *scalars,
        )

    def decode(self, packed, gateup, down):
        self._check(packed, torch.uint8, (self.bytes,), "packed expert")
        self._check(gateup, torch.bfloat16, (2 * self.i, self.h), "gate/up")
        self._check(down, torch.bfloat16, (self.h, self.i), "down")
        require_disjoint((gateup, down), (packed, self.metadata))
        self._launch(self._decode, (packed, gateup, down, self.metadata), self.segments)

    def gather(self, x, order, out, first, rows, topk):
        self._check(x, torch.bfloat16, name="activation")
        self._check(order, torch.int64, name="route order")
        self._check(out, torch.bfloat16, (rows, self.h), "gather output")
        if (
            x.ndim != 2
            or x.shape[1] != self.h
            or topk < 1
            or order.ndim != 1
            or order.numel() != x.shape[0] * topk
            or first < 0
            or rows < 0
            or first + rows > order.numel()
        ):
            raise ValueError("invalid gather shape or route interval")
        require_disjoint((out,), (x, order))
        self._launch(self._gather, (x, order, out), first, rows, self.h, topk)

    def activate(self, gateup, out, rows, limit=10.0):
        self._check(gateup, torch.bfloat16, (rows, 2 * self.i), "gate/up activation")
        self._check(out, torch.bfloat16, (rows, self.i), "activated output")
        if not math.isfinite(limit):
            raise ValueError("nonfinite activation clamp")
        require_disjoint((out,), (gateup,))
        self._launch(self._activate, (gateup, out), rows, self.i, limit)

    def scatter(self, x, order, weights, out, first, rows, topk):
        self._check(x, torch.bfloat16, (rows, self.h), "expert output")
        self._check(out, torch.float32, name="routed accumulator")
        self._check(order, torch.int64, name="route order")
        self._check(weights, torch.float32, name="route weights")
        if (
            out.ndim != 2
            or out.shape[1] != self.h
            or weights.shape != (out.shape[0], topk)
            or order.shape != (weights.numel(),)
            or first < 0
            or rows < 0
            or first + rows > order.numel()
        ):
            raise ValueError("invalid scatter shape or route interval")
        require_disjoint((out,), (x, order, weights))
        self._launch(self._scatter, (x, order, weights, out), first, rows, self.h, topk)
