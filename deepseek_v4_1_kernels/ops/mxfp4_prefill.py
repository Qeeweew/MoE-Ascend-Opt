"""910B MXFP4 streaming decode and bounded routed-expert primitives.

CPU workers stage compact 8x1024 signed-rank tiles and uint8(E8M0-1) scales into a
bounded pinned ring. Payload size is unchanged; no second host model copy.
"""

from __future__ import annotations

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.paths import native_library_path
from deepseek_v4_1_kernels.runtime.native import (
    NativeOperator,
    load_library,
    record_inputs,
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
            *tensors,
            *scalars,
        )

    def decode(self, packed, gateup, down):
        self._launch(self._decode, (packed, gateup, down, self.metadata))

    def gather(self, x, order, out, first, rows, topk):
        self._launch(self._gather, (x, order, out), first)

    def activate(self, gateup, out, rows, limit=10.0):
        self._launch(self._activate, (gateup, out), limit)

    def scatter(self, x, order, weights, out, first, rows, topk):
        self._launch(self._scatter, (x, order, weights, out), first)
