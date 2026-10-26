"""Standalone per-request CED tail maps and byte-exact typed row movement."""

from __future__ import annotations

import ctypes as C
import math
import os
from pathlib import Path
from typing import NamedTuple

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.paths import ROOT
from deepseek_v4_1_kernels.runtime.native import NativeOperator, load_library, overlaps


class TailMetadata(NamedTuple):
    row_map: torch.Tensor
    tail_cu: torch.Tensor
    request_ids: torch.Tensor
    live_count: torch.Tensor


def tail_capacity(cu_cpu, window=128):
    """Host scheduler helper; reads CPU metadata only, never device .item()."""
    if isinstance(cu_cpu, torch.Tensor) and cu_cpu.device.type != "cpu":
        raise ValueError("requires CPU cu")
    cu = torch.as_tensor(cu_cpu, dtype=torch.int64, device="cpu")
    if (
        cu.ndim != 1
        or not cu.numel()
        or int(cu[0]) != 0
        or bool((cu[1:] < cu[:-1]).any())
    ):
        raise ValueError("invalid cu")
    if window < 1 or int(cu[-1]) > 2147483647:
        raise ValueError("window/count exceeds INT32 contract")
    return int((cu[1:] - cu[:-1]).clamp_max(window).sum())


class CED(NativeOperator):
    def __init__(self, *, device="npu:0", library_dir=None):
        super().__init__(device)
        root = Path(
            library_dir or os.environ.get("DSV41_NATIVE_DIR", ROOT / "build/native")
        )
        self._library = load_library((root / "libdsv41_ced.so").resolve())
        self._metadata = self._library.dsv41_ced_metadata_launch
        self._metadata.argtypes = (
            [C.c_void_p] + [C.c_void_p] * 5 + [C.c_uint32, C.c_uint32, C.c_int64]
        )
        self._metadata.restype = None
        self._copy = self._library.dsv41_ced_copy_launch
        self._copy.argtypes = (
            [C.c_void_p, C.c_uint32]
            + [C.c_void_p] * 3
            + [C.c_int64] * 4
            + [C.c_uint32] * 3
        )
        self._copy.restype = None
        self._last = ()

    def _queue(self, fn, args):
        stream = torch.npu.current_stream(self.device)
        self._last = tuple(x for x in args if isinstance(x, torch.Tensor))
        for x in self._last:
            x.record_stream(stream)
        with torch.npu.device(self.device):
            fn(
                int(stream.npu_stream),
                *(x.data_ptr() if isinstance(x, torch.Tensor) else x for x in args),
            )

    def metadata(self, cu, *, window=128, capacity=None, out=None):
        """cu INT32[B+1] -> tail maps. capacity defaults B*window for Graph.

        Eager callers can pass tail_capacity(cu_cpu) to avoid padding short
        prompts. Spare row_map/request_ids=-1. live_count is device INT32[1].
        Insufficient capacity publishes no rows and reports -required_count.
        """
        self._check(cu, torch.int32, name="cu")
        if cu.ndim != 1 or cu.numel() < 1:
            raise ValueError("cu must be [B+1]")
        b = cu.numel() - 1
        if window < 1 or window > 2147483647:
            raise ValueError("invalid window")
        capacity = b * window if capacity is None else int(capacity)
        if capacity < 0 or capacity > 2147483647:
            raise ValueError("invalid capacity")
        if out is None:
            out = TailMetadata(
                torch.empty((capacity,), dtype=torch.int32, device=self.device),
                torch.empty((b + 1,), dtype=torch.int32, device=self.device),
                torch.empty((capacity,), dtype=torch.int32, device=self.device),
                torch.empty((1,), dtype=torch.int32, device=self.device),
            )
        if not isinstance(out, TailMetadata):
            raise ValueError("out must be TailMetadata")
        for x, shape in (
            (out.row_map, (capacity,)),
            (out.tail_cu, (b + 1,)),
            (out.request_ids, (capacity,)),
            (out.live_count, (1,)),
        ):
            self._check(x, torch.int32, shape, "metadata output")
        outputs = tuple(out)
        for i, dst in enumerate(outputs):
            for src in (cu,) + outputs[:i]:
                if overlaps(dst, src):
                    raise ValueError("metadata output aliases input/output")
        self._queue(
            self._metadata,
            (
                cu,
                out.row_map,
                out.request_ids,
                out.tail_cu,
                out.live_count,
                b,
                window,
                capacity,
            ),
        )
        return out

    def _row_copy(self, source, row_map, out, scatter, fill):
        if source.dtype not in (
            torch.bfloat16,
            torch.float32,
            torch.int32,
            torch.int64,
        ):
            raise ValueError("unsupported row dtype")
        self._check(source, source.dtype, name="source")
        self._check(row_map, torch.int32, name="row_map")
        if source.ndim < 1 or row_map.ndim != 1:
            raise ValueError("row axes required")
        r = row_map.numel()
        if scatter:
            if source.shape[0] != r or out is None:
                raise ValueError("scatter requires [map_rows,...] updates and output")
        else:
            out = (
                torch.empty(
                    (r, *source.shape[1:]), dtype=source.dtype, device=self.device
                )
                if out is None
                else out
            )
        self._check(out, source.dtype, name="out")
        if (
            out.ndim != source.ndim
            or tuple(out.shape[1:]) != tuple(source.shape[1:])
            or (not scatter and out.shape[0] != r)
        ):
            raise ValueError("row shape mismatch")
        if fill not in (0, -1) or (
            fill == -1 and source.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("fill=-1 is only for integer metadata")
        if overlaps(out, source) or overlaps(out, row_map):
            raise ValueError("row movement output aliases input")
        row_bytes = math.prod(source.shape[1:]) * source.element_size()
        group = 32 // math.gcd(row_bytes, 32)
        if r and row_bytes:
            self._queue(
                self._copy,
                (
                    self.cores,
                    source,
                    row_map,
                    out,
                    r,
                    source.shape[0],
                    out.shape[0],
                    row_bytes,
                    group,
                    int(scatter),
                    255 if fill == -1 else 0,
                ),
            )
        return out

    def gather(self, source, row_map, *, out=None, fill=0):
        """Gather first-axis rows. Invalid map rows fill0, or integer -1."""
        return self._row_copy(source, row_map, out, False, fill)

    def scatter(self, updates, row_map, out):
        """Scatter rows in place; invalid maps skip and unselected rows persist.

        Repeated destinations use the final update row. Inputs must not alias.
        """
        return self._row_copy(updates, row_map, out, True, 0)
