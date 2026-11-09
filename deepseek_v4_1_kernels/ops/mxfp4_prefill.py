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
        if isinstance(layout, torch.Tensor) and layout.device.type != "cpu":
            raise ValueError("decode layout must be CPU configuration")
        entries = torch.as_tensor(layout, dtype=torch.int64, device="cpu").reshape(-1).tolist()
        self.library = load_library(native_library_path(directory=library_dir))
        if self.library.mxfp4_packed_abi() != 4:
            raise RuntimeError("incompatible MXFP4 staging ABI")
        self.decode_plan = torch.classes.dsv41.Mxfp4DecodePlan(entries, hidden, intermediate, self.device.index, 0)
        self.bytes, self.segments = self.decode_plan.byte_size(), self.decode_plan.segments()
        self._decode = self.decode_plan.decode
        for name in ("gather", "scatter", "activate"):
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
        self._launch(self._decode, (packed, gateup, down))

    def gather(self, x, order, out, first):
        self._launch(self._gather, (x, order, out), first)

    def activate(self, gateup, out, limit=10.0):
        self._launch(self._activate, (gateup, out), limit)

    def scatter(self, x, order, weights, out, first):
        self._launch(self._scatter, (x, order, weights, out), first)

    def bind_gather(self, x, order, out, first=0):
        from functools import partial
        self.library.prepare_mxfp4_gather(x, order, out, first)
        return partial(self.gather, x, order, out, first)

    def bind_activate(self, gateup, out, limit=10.0):
        from functools import partial
        self.library.prepare_mxfp4_activate(gateup, out, limit)
        return partial(self.activate, gateup, out, limit)

    def bind_scatter(self, x, order, weights, out, first=0):
        from functools import partial
        self.library.prepare_mxfp4_scatter(x, order, weights, out, first)
        return partial(self.scatter, x, order, weights, out, first)
