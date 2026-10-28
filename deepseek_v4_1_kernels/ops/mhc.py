"""Independent V4.1 mHC projection, triplet, combine/norm, post and head.

Build explicitly before use. Forward never compiles or calls a framework
fallback. ``previous_pre`` belongs to the preceding connection in V4.1.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.config import V41
from deepseek_v4_1_kernels.paths import ROOT, native_library_path
from deepseek_v4_1_kernels.runtime.ascendflow import load_kernel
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
    projection: torch.Tensor
    triplet: Triplet
    square_sum: torch.Tensor


class PreResult(NamedTuple):
    input: torch.Tensor
    triplet: Triplet


def _residual(value):
    if (
        not isinstance(value, torch.Tensor)
        or value.dtype != torch.bfloat16
        or value.ndim != 3
        or value.shape[1:] != (4, V41.hidden)
        or value.device.type != "npu"
        or value.device.index != 0
        or not value.is_contiguous()
    ):
        raise ValueError(
            f"residual must be contiguous BF16 [M,4,{V41.hidden}] on NPU-0"
        )
    return value.shape[0], value.device


class MHC:
    BM = 128
    PK = 2048
    GROUPS = 20
    SLOTS = 2

    def __init__(
        self, runtime=None, artifacts=None, *, native_library=None, rms_eps=1e-20
    ):
        artifacts = Path(artifacts or ROOT / "build/af")
        self.project_kernel = load_kernel(
            runtime, (artifacts / "mhc_project/mhc_project.so").resolve(), "mhc_project"
        )
        self.combine_kernel = load_kernel(
            runtime,
            (artifacts / "mhc_combine_norm/mhc_combine_norm.so").resolve(),
            "mhc_combine_norm",
        )
        self.post_kernel = load_kernel(
            runtime, (artifacts / "mhc_post/mhc_post.so").resolve(), "mhc_post"
        )
        self.lib = load_library(native_library_path(native_library))
        self.rms_eps = float(rms_eps)
        self.runtime, self.artifacts = self.project_kernel.runtime, artifacts
        self.collapse_kernel = None
        self._rings = {}
        if self.rms_eps <= 0:
            raise ValueError("mHC RMS epsilon must be positive")

    @staticmethod
    def k_splits(m):
        tiles = max(1, (m + MHC.BM - 1) // MHC.BM)
        return min(V41.mhc_width // MHC.PK, max(1, MHC.GROUPS // tiles))

    @staticmethod
    def workspace(residual):
        m, device = _residual(residual)
        rows = (m + MHC.BM - 1) // MHC.BM * MHC.BM
        splits = MHC.k_splits(m)
        return Workspace(
            torch.empty(
                (splits, rows, 32),
                dtype=torch.float32,
                device=device,
            ),
            Triplet(
                torch.empty((m, 4), dtype=torch.float32, device=device),
                torch.empty((m, 4), dtype=torch.float32, device=device),
                torch.empty((m, 4, 4), dtype=torch.float32, device=device),
            ),
            torch.empty((splits, rows), dtype=torch.float32, device=device),
        )

    def stats(self, residual, fn, scale, base, *, workspace=None):
        """Full FP32 fn projection + RMS + pre/post/20-step Sinkhorn.

        A caller-owned workspace gives stable addresses and allocation-free
        Graph replay. Keep it, inputs and operator/runtime alive with the Graph.
        """
        m, device = _residual(residual)
        check_tensor(residual, torch.bfloat16, (m, 4, V41.hidden), device, "residual")
        check_tensor(fn, torch.float32, (24, V41.mhc_width), device, "fn")
        check_tensor(scale, torch.float32, (3,), device, "scale")
        check_tensor(base, torch.float32, (24,), device, "base")
        workspace = self.workspace(residual) if workspace is None else workspace
        projection, triplet, squares = workspace
        rows = (m + self.BM - 1) // self.BM * self.BM
        splits = self.k_splits(m)
        check_tensor(
            projection,
            torch.float32,
            (splits, rows, 32),
            device,
            "projection",
        )
        check_tensor(squares, torch.float32, (splits, rows), device, "square_sum")
        for value, shape, name in (
            (triplet.pre, (m, 4), "pre"),
            (triplet.post, (m, 4), "post"),
            (triplet.comb, (m, 4, 4), "comb"),
        ):
            check_tensor(value, torch.float32, shape, device, name)
        require_disjoint((projection, squares, *triplet), (residual, fn, scale, base))
        if m == 0:
            return triplet
        self._project(residual, fn, projection, squares)
        with torch.npu.device(0):
            self.lib.mhc_reduce_stats(
                min(40, m),
                projection,
                squares,
                scale,
                base,
                triplet.pre,
                triplet.post,
                triplet.comb,
                m,
                rows,
                splits,
                residual.shape[1] * residual.shape[2],
                self.rms_eps,
            )
        return triplet

    def _project(self, residual, fn, projection, squares):
        # The generic runtime binds scalars per shape. Own the static rings
        # here so changing M does not retain another 40 MiB arena each time.
        stream = torch.npu.current_stream(residual.device)
        key = int(stream.npu_stream)
        if key not in self._rings:
            shape = (self.GROUPS, self.SLOTS, self.BM)
            self._rings[key] = (
                torch.empty(
                    (*shape, self.PK),
                    dtype=torch.float32,
                    device=residual.device,
                ),
                torch.empty((*shape, 32), dtype=torch.float32, device=residual.device),
            )
        inputs, products = self._rings[key]
        projection.zero_()
        squares.zero_()
        self.project_kernel(
            Residual=residual.view(residual.shape[0], V41.mhc_width),
            Fn=fn,
            Projection=projection,
            SquareSum=squares,
            Inputs=inputs,
            Products=products,
        )

    def combine(self, residual, previous_pre, norm_weight, *, out=None):
        """BF16 collapse then FP32 main RMSNorm with an FP32 norm weight.

        ``previous_pre=None`` is the first connection and selects stream zero.
        The main norm epsilon is the artifact's NORM_EPS (default 1e-20).
        """
        m, device = _residual(residual)
        check_tensor(residual, torch.bfloat16, (m, 4, V41.hidden), device, "residual")
        check_tensor(norm_weight, torch.float32, (V41.hidden,), device, "norm_weight")
        initial = previous_pre is None
        if initial:
            previous_pre = torch.empty((m, 4), dtype=torch.float32, device=device)
        else:
            check_tensor(previous_pre, torch.float32, (m, 4), device, "previous_pre")
        out = (
            torch.empty((m, V41.hidden), dtype=torch.bfloat16, device=device)
            if out is None
            else out
        )
        check_tensor(out, torch.bfloat16, (m, V41.hidden), device, "out")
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
        check_tensor(residual, torch.bfloat16, (m, 4, V41.hidden), device, "residual")
        check_tensor(x, torch.bfloat16, (m, V41.hidden), device, "x")
        check_tensor(post, torch.float32, (m, 4), device, "post")
        check_tensor(comb, torch.float32, (m, 4, 4), device, "comb")
        out = torch.empty_like(residual) if out is None else out
        check_tensor(out, torch.bfloat16, (m, 4, V41.hidden), device, "out")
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
        if residual.ndim == 2 and residual.shape[1] == V41.mhc_width:
            residual = residual.view(-1, 4, V41.hidden)
        m, device = residual.shape[0], residual.device
        check_tensor(residual, torch.float32, (m, 4, V41.hidden), device, "residual")
        check_tensor(last_pre, torch.float32, (m, 4), device, "last_pre")
        out = (
            torch.empty((m, V41.hidden), dtype=torch.bfloat16, device=device)
            if out is None
            else out
        )
        check_tensor(out, torch.bfloat16, (m, V41.hidden), device, "out")
        require_disjoint((out,), (residual, last_pre))
        if m:
            if self.collapse_kernel is None:
                self.collapse_kernel = load_kernel(
                    self.runtime,
                    (self.artifacts / "mhc_collapse/mhc_collapse.so").resolve(),
                    "mhc_collapse",
                )
            self.collapse_kernel(Residual=residual, PreviousPre=last_pre, Out=out)
        return out
