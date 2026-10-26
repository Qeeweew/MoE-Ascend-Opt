"""Explicit Ascend C comparator for the production AscendFlow draft gather."""

import ctypes as C
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.paths import ROOT
from deepseek_v4_1_kernels.runtime.native import (
    check_tensor as _tensor,
)
from deepseek_v4_1_kernels.runtime.native import (
    require_disjoint as _disjoint,
)


class NativeDraftWindow:
    """Persistent per-request BF16 window and padded INT32 visible-count rows.

    Context has128 rows; every query also sees the complete current draft block.
    The caller sizes capacity for128+maximum per-request draft rows, rounded128.
    No batch limit: additional requests are handled by the40-worker grid stride.
    """

    def __init__(self, batch, *, capacity=256, library=None, device="npu:0"):
        if batch < 0 or capacity < 128 or capacity % 128:
            raise ValueError("nonnegative batch and128-aligned capacity required")
        self.device = torch.device(device)
        if self.device.type != "npu":
            raise ValueError("requires NPU")
        if self.device.index is None:
            self.device = torch.device("npu", torch.npu.current_device())
        self.batch, self.capacity = batch, capacity
        self.window = torch.empty(
            (batch, capacity, 512), dtype=torch.bfloat16, device=self.device
        )
        self.visible = torch.empty((batch, 8), dtype=torch.int32, device=self.device)
        self.library = C.CDLL(
            str(
                Path(
                    library or ROOT / "build/native/libdsv41_draft_window.so"
                ).resolve()
            )
        )
        self.launch = self.library.dsv41_draft_window_launch
        self.launch.argtypes = (
            [C.c_void_p, C.c_uint32] + [C.c_void_p] * 6 + [C.c_int64] * 4
        )
        self.launch.restype = None
        self._last_tensors = ()

    def gather(self, kv, table, cu, lengths):
        if kv.ndim != 4 or tuple(kv.shape[1:]) != (128, 1, 512):
            raise ValueError("KV must be BF16[pages,128,1,512]")
        _tensor(kv, torch.bfloat16, kv.shape, self.device, "kv")
        if table.ndim != 2 or table.shape[0] != self.batch or table.shape[1] == 0:
            raise ValueError("table must be INT32[batch,positive capacity]")
        _tensor(table, torch.int32, table.shape, self.device, "table")
        _tensor(cu, torch.int32, (self.batch + 1,), self.device, "cu")
        _tensor(lengths, torch.int32, (self.batch,), self.device, "lengths")
        args = (kv, table, cu, lengths, self.window, self.visible)
        _disjoint(args[-2:], args[:-2])
        stream = torch.npu.current_stream(self.device)
        self._last_tensors = args
        for tensor in args:
            tensor.record_stream(stream)
        if self.batch == 0:
            return self.window, self.visible
        self.launch(
            stream.npu_stream,
            min(40, self.batch),
            *(x.data_ptr() for x in args),
            self.batch,
            self.capacity,
            kv.shape[0],
            table.shape[1],
        )
        return self.window, self.visible
