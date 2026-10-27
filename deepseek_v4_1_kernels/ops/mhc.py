"""Independent V4.1 mHC projection, triplet, combine/norm, post and head.

Build explicitly before use. Forward never compiles or calls a framework
fallback. ``previous_pre`` belongs to the preceding connection in V4.1.
"""

from __future__ import annotations

import ctypes
from functools import cache
from pathlib import Path
from typing import NamedTuple

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.paths import ROOT
from deepseek_v4_1_kernels.runtime.native import (
    check_tensor,
    load_library,
    require_disjoint,
)


class Triplet(NamedTuple):
    pre: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor


class Workspace(NamedTuple):
    partial: torch.Tensor
    triplet: Triplet


class PreResult(NamedTuple):
    input: torch.Tensor
    triplet: Triplet


@cache
def _native(path):
    lib = load_library(Path(path).resolve())
    lib.dsv41_mhc_sinkhorn_launch.argtypes = (
        [ctypes.c_void_p, ctypes.c_uint32]
        + [ctypes.c_void_p] * 6
        + [ctypes.c_int64, ctypes.c_float]
    )
    lib.dsv41_mhc_sinkhorn_launch.restype = None
    return lib


def _residual(value):
    if (
        not isinstance(value, torch.Tensor)
        or value.dtype != torch.bfloat16
        or value.ndim != 3
        or value.shape[1:] != (4, 5120)
        or value.device.type != "npu"
        or value.device.index != 0
        or not value.is_contiguous()
    ):
        raise ValueError("residual must be contiguous BF16 [M,4,5120] on NPU-0")
    return value.shape[0], value.device


class MHC:
    def __init__(self, runtime, artifacts=None, *, native_library=None, rms_eps=1e-20):
        artifacts = Path(artifacts or ROOT / "build/af")
        self.project_kernel = runtime.kernel(
            (artifacts / "mhc_project/mhc_project.so").resolve(), "mhc_project"
        )
        self.combine_kernel = runtime.kernel(
            (artifacts / "mhc_combine_norm/mhc_combine_norm.so").resolve(),
            "mhc_combine_norm",
        )
        self.post_kernel = runtime.kernel(
            (artifacts / "mhc_post/mhc_post.so").resolve(), "mhc_post"
        )
        self.lib = _native(
            Path(native_library or ROOT / "build/native/libdsv41_mhc.so").resolve()
        )
        self.rms_eps = float(rms_eps)
        self.runtime, self.artifacts = runtime, artifacts
        self.collapse_kernel = None
        if self.rms_eps <= 0:
            raise ValueError("mHC RMS epsilon must be positive")

    @staticmethod
    def workspace(residual):
        m, device = _residual(residual)
        return Workspace(
            torch.empty((m, 40, 32), dtype=torch.float32, device=device),
            Triplet(
                torch.empty((m, 4), dtype=torch.float32, device=device),
                torch.empty((m, 4), dtype=torch.float32, device=device),
                torch.empty((m, 4, 4), dtype=torch.float32, device=device),
            ),
        )

    def stats(self, residual, fn, scale, base, *, workspace=None):
        """Full FP32 fn projection + RMS + pre/post/20-step Sinkhorn.

        A caller-owned workspace gives stable addresses and allocation-free
        Graph replay. Keep it, inputs and operator/runtime alive with the Graph.
        """
        m, device = _residual(residual)
        check_tensor(residual, torch.bfloat16, (m, 4, 5120), device, "residual")
        check_tensor(fn, torch.float32, (24, 20480), device, "fn")
        check_tensor(scale, torch.float32, (3,), device, "scale")
        check_tensor(base, torch.float32, (24,), device, "base")
        workspace = self.workspace(residual) if workspace is None else workspace
        partial, triplet = workspace
        check_tensor(partial, torch.float32, (m, 40, 32), device, "partial")
        for value, shape, name in (
            (triplet.pre, (m, 4), "pre"),
            (triplet.post, (m, 4), "post"),
            (triplet.comb, (m, 4, 4), "comb"),
        ):
            check_tensor(value, torch.float32, shape, device, name)
        require_disjoint((partial, *triplet), (residual, fn, scale, base))
        if m == 0:
            return triplet
        self.project_kernel(Residual=residual, Fn=fn, Partial=partial)
        stream = torch.npu.current_stream(device)
        with torch.npu.device(0):
            self.lib.dsv41_mhc_sinkhorn_launch(
                stream.npu_stream,
                min(40, m),
                partial.data_ptr(),
                scale.data_ptr(),
                base.data_ptr(),
                triplet.pre.data_ptr(),
                triplet.post.data_ptr(),
                triplet.comb.data_ptr(),
                m,
                self.rms_eps,
            )
        for value in (partial, scale, base, *triplet):
            value.record_stream(stream)
        return triplet

    def combine(self, residual, previous_pre, norm_weight, *, out=None):
        """BF16 collapse then FP32 main RMSNorm with an FP32 norm weight.

        ``previous_pre=None`` is the first connection and selects stream zero.
        The main norm epsilon is the artifact's NORM_EPS (default 1e-20).
        """
        m, device = _residual(residual)
        check_tensor(residual, torch.bfloat16, (m, 4, 5120), device, "residual")
        check_tensor(norm_weight, torch.float32, (5120,), device, "norm_weight")
        initial = previous_pre is None
        if initial:
            previous_pre = torch.empty((m, 4), dtype=torch.float32, device=device)
        else:
            check_tensor(previous_pre, torch.float32, (m, 4), device, "previous_pre")
        out = (
            torch.empty((m, 5120), dtype=torch.bfloat16, device=device)
            if out is None
            else out
        )
        check_tensor(out, torch.bfloat16, (m, 5120), device, "out")
        require_disjoint((out,), (residual, previous_pre, norm_weight))
        if m:
            self.combine_kernel(
                Residual=residual,
                PreviousPre=previous_pre,
                NormWeight=norm_weight,
                Out=out,
                Initial=int(initial),
            )
        return out

    def pre(
        self,
        residual,
        fn,
        scale,
        base,
        norm_weight,
        previous_pre=None,
        *,
        workspace=None,
        out=None,
    ):
        """Return current triplet and input mixed with the preceding pre.

        These two operations can also be called independently on caller-managed
        streams. The new triplet.pre is deliberately not used for this input.
        """
        triplet = self.stats(residual, fn, scale, base, workspace=workspace)
        return PreResult(
            self.combine(residual, previous_pre, norm_weight, out=out), triplet
        )

    def post(self, x, residual, post, comb, *, out=None):
        m, device = _residual(residual)
        check_tensor(residual, torch.bfloat16, (m, 4, 5120), device, "residual")
        check_tensor(x, torch.bfloat16, (m, 5120), device, "x")
        check_tensor(post, torch.float32, (m, 4), device, "post")
        check_tensor(comb, torch.float32, (m, 4, 4), device, "comb")
        out = torch.empty_like(residual) if out is None else out
        check_tensor(out, torch.bfloat16, (m, 4, 5120), device, "out")
        require_disjoint((out,), (x, residual, post, comb))
        if m:
            self.post_kernel(X=x, Residual=residual, Post=post, Comb=comb, Out=out)
        return out

    def head(self, residual, last_pre, norm_weight, *, out=None):
        """V4.1 head: last_pre collapse + final norm; no learned V4 head fn."""
        if last_pre is None:
            raise ValueError("V4.1 head requires the last connection's pre")
        return self.combine(residual, last_pre, norm_weight, out=out)

    def collapse(self, residual, last_pre, *, out=None):
        """FP32 upstream head state -> BF16 rows, with its norm left separate."""
        if residual.device.type != "npu" or residual.device.index != 0:
            raise ValueError("head residual must reside on logical NPU-0")
        if residual.ndim == 2 and residual.shape[1] == 20480:
            residual = residual.view(-1, 4, 5120)
        m, device = residual.shape[0], residual.device
        check_tensor(residual, torch.float32, (m, 4, 5120), device, "residual")
        check_tensor(last_pre, torch.float32, (m, 4), device, "last_pre")
        out = torch.empty((m, 5120), dtype=torch.bfloat16, device=device) if out is None else out
        check_tensor(out, torch.bfloat16, (m, 5120), device, "out")
        require_disjoint((out,), (residual, last_pre))
        if m:
            if self.collapse_kernel is None:
                self.collapse_kernel = self.runtime.kernel(
                    (self.artifacts / "mhc_collapse/mhc_collapse.so").resolve(),
                    "mhc_collapse",
                )
            self.collapse_kernel(Residual=residual, PreviousPre=last_pre, Out=out)
        return out
