"""Two-launch FP32 DSpark verify-budget scheduling, independent of SGLang."""

from __future__ import annotations

import ctypes as C
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.paths import ROOT
from deepseek_v4_1_kernels.runtime.native import NativeOperator, load_library, overlaps


class DSparkSchedule(NativeOperator):
    def __init__(self, *, library=None, device="npu:0"):
        super().__init__(device)
        path = Path(library or ROOT / "build/native/libdsv41_dspark_schedule.so")
        self.library = load_library(path.resolve())
        self.prepare = self.library.dsv41_dspark_schedule_prepare_launch
        self.prepare.argtypes = (
            [C.c_void_p, C.c_uint32, C.c_void_p, C.c_void_p]
            + [C.c_int64] * 4
            + [C.c_float]
        )
        self.prepare.restype = None
        self.finish = self.library.dsv41_dspark_schedule_finish_launch
        self.finish.argtypes = [C.c_void_p, C.c_uint32, C.c_void_p, C.c_void_p] + [
            C.c_int64
        ] * 6
        self.finish.restype = None
        self._last = ()

    @staticmethod
    def workspace_shape(rows, gamma, max_verify_len=0):
        maximum = max_verify_len or gamma + 1
        return min(maximum, gamma), (rows + 7) // 8 * 8

    def __call__(
        self,
        confidence,
        budget,
        *,
        min_verify_len=1,
        max_verify_len=0,
        survival_eps=1e-6,
        survival=None,
        out=None,
    ):
        self._check(confidence, torch.float32, name="confidence")
        if confidence.ndim != 2 or confidence.shape[1] < 1:
            raise ValueError("confidence requires FP32 [requests,gamma], gamma>=1")
        rows, gamma = confidence.shape
        minimum, maximum = int(min_verify_len), int(max_verify_len) or gamma + 1
        if not 0 <= minimum <= maximum <= gamma + 1 or maximum >= 2**31:
            raise ValueError("require 0<=min<=max<=gamma+1 and INT32 output lengths")
        eps = float(survival_eps)
        if eps < 0:
            raise ValueError("survival_eps must be nonnegative")
        budget = int(budget)
        if not -(2**63) <= budget < 2**63:
            raise ValueError("budget must fit INT64")
        shape = self.workspace_shape(rows, gamma, maximum)
        survival = (
            torch.empty(shape, dtype=torch.float32, device=self.device)
            if survival is None
            else survival
        )
        out = (
            torch.empty(rows, dtype=torch.int32, device=self.device)
            if out is None
            else out
        )
        self._check(survival, torch.float32, shape, "survival")
        self._check(out, torch.int32, (rows,), "out")
        if (
            overlaps(survival, confidence)
            or overlaps(out, confidence)
            or overlaps(survival, out)
        ):
            raise ValueError("schedule input, workspace and output must not alias")
        self._last = confidence, survival, out
        if not rows:
            return out
        stream = torch.npu.current_stream(self.device)
        for tensor in self._last:
            tensor.record_stream(stream)
        columns, stride = shape
        blocks = min(self.cores, (rows + 7) // 8)
        with torch.npu.device(self.device):
            if budget > 0:
                self.prepare(
                    stream.npu_stream,
                    blocks,
                    confidence.data_ptr(),
                    survival.data_ptr(),
                    rows,
                    gamma,
                    columns,
                    stride,
                    eps,
                )
            self.finish(
                stream.npu_stream,
                blocks,
                survival.data_ptr(),
                out.data_ptr(),
                rows,
                columns,
                stride,
                budget,
                minimum,
                maximum,
            )
        return out
