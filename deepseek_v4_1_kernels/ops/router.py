"""V4.1 ungrouped sqrtsoftplus routing:384/top6 and DSpark128/top3."""

from __future__ import annotations

import ctypes as C
import math
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.paths import ROOT
from deepseek_v4_1_kernels.runtime.native import NativeOperator, load_library, overlaps, record_inputs


class Router(NativeOperator):
    def __init__(self, *, device="npu:0", library_dir=None):
        super().__init__(device)
        root = Path(
            library_dir or os.environ.get("DSV41_NATIVE_DIR", ROOT / "build/native")
        )
        self._library = load_library((root / "libdsv41_router.so").resolve())
        self._launch = self._library.dsv41_router_launch
        self._launch.argtypes = (
            [C.c_void_p, C.c_uint32]
            + [C.c_void_p] * 5
            + [C.c_int64, C.c_uint32, C.c_float]
        )
        self._launch.restype = None
        self._last = ()

    def __call__(
        self,
        logits,
        correction_bias=None,
        *,
        factor=1.5,
        valid_rows=None,
        alternate_bias=None,
        image_mask=None,
        ids_out=None,
        weights_out=None,
    ):
        """Return (INT32 expert IDs, FP32 weights), ordered by rank descending.

        Bias affects selection only. NaN ranks first; lowest ID wins all ties.
        Weights normalize bias-free sqrtsoftplus scores by sum+1e-20, then factor.
        factor=1 retains output scaling for the caller. valid_rows is a device
        INT32 scalar; padding produces ids=-1 and weights=0.
        """
        self._check(logits, torch.float32, name="logits")
        if logits.ndim != 2 or logits.shape[1] not in (128, 384):
            raise ValueError("logits must be [M,384] or [M,128]")
        m, e = logits.shape
        k = 6 if e == 384 else 3
        if correction_bias is not None:
            self._check(correction_bias, torch.float32, (e,), "correction_bias")
        if valid_rows is not None:
            self._check(valid_rows, torch.int32, (1,), "valid_rows")
        if (alternate_bias is None) != (image_mask is None):
            raise ValueError("alternate_bias and image_mask must be provided together")
        if alternate_bias is not None:
            self._check(alternate_bias, torch.float32, (e,), "alternate_bias")
            self._check(image_mask, torch.int32, (m,), "image_mask")
        if not math.isfinite(factor):
            raise ValueError("factor must be finite")
        ids_out = (
            torch.empty((m, k), dtype=torch.int32, device=self.device)
            if ids_out is None
            else ids_out
        )
        weights_out = (
            torch.empty((m, k), dtype=torch.float32, device=self.device)
            if weights_out is None
            else weights_out
        )
        self._check(ids_out, torch.int32, (m, k), "ids_out")
        self._check(weights_out, torch.float32, (m, k), "weights_out")
        for dst in (ids_out, weights_out):
            for src in (logits, correction_bias, valid_rows, alternate_bias, image_mask):
                if overlaps(dst, src):
                    raise ValueError("router output aliases input")
        if overlaps(ids_out, weights_out):
            raise ValueError("router outputs overlap")
        stream = torch.npu.current_stream(self.device)
        record_inputs(self, (logits, correction_bias, valid_rows, alternate_bias,
                             image_mask, ids_out, weights_out), stream)
        if m:
            launch = self._launch
            extra = ()
            if alternate_bias is not None:
                launch = self._library.dsv41_router_vl_launch
                launch.argtypes = self._launch.argtypes + [C.c_void_p, C.c_void_p]
                launch.restype = None
                extra = (alternate_bias.data_ptr(), image_mask.data_ptr())
            with torch.npu.device(self.device):
                launch(
                    int(stream.npu_stream),
                    self.cores,
                    logits.data_ptr(),
                    correction_bias.data_ptr() if correction_bias is not None else 0,
                    ids_out.data_ptr(),
                    weights_out.data_ptr(),
                    valid_rows.data_ptr() if valid_rows is not None else 0,
                    m,
                    e,
                    factor,
                    *extra,
                )
        return ids_out, weights_out
