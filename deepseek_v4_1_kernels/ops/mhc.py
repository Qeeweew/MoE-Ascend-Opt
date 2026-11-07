"""Independent V4.1 mHC projection, triplet, combine/norm, post and head.

Prepare JIT kernels before capture.
``previous_pre`` belongs to the preceding connection in V4.1.
"""

from __future__ import annotations

import os
from typing import NamedTuple

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.ascendflow_ops.mhc import (
    mhc_collapse,
    mhc_combine_norm,
    mhc_mean_packed,
    mhc_post,
    mhc_post_combine_norm,
    mhc_reduce_stats,
    mhc_stats_post,
)
from deepseek_v4_1_kernels.ascendflow_ops.mhc_batched import mhc_reduce_stats_batched
from deepseek_v4_1_kernels.ascendflow_ops.mhc_project import (
    mhc_project,
    mhc_project_vector,
)
from deepseek_v4_1_kernels.config import V41
from deepseek_v4_1_kernels.runtime.native import (
    check_tensor,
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
        or not value.is_contiguous()
    ):
        raise ValueError(
            f"residual must be contiguous BF16 [M,4,{V41.hidden}] on an NPU"
        )
    return value.shape[0], value.device


class MHC:
    BM = 128
    PK = 2048
    GROUPS = 20
    SLOTS = 2

    def __init__(self, runtime=None, *, rms_eps=1e-20):
        self.rms_eps = float(rms_eps)
        if not self.rms_eps > 0:
            raise ValueError("mHC RMS epsilon must be positive")
        self.project_kernel = mhc_project.compile(runtime=runtime, D=V41.hidden)
        self.runtime = self.project_kernel.runtime
        self.compact_project_kernel = (
            mhc_project.compile(runtime=self.runtime, D=V41.hidden, BM=64)
            if self.project_geometry(9)[0] == 64
            else None
        )
        self.vector_project_kernel = mhc_project_vector.compile(
            runtime=self.runtime, D=V41.hidden
        )
        self.combine_kernel = mhc_combine_norm.compile(
            runtime=self.runtime, D=V41.hidden
        )
        self.post_kernel = mhc_post.compile(runtime=self.runtime, D=V41.hidden)
        self.post_combine_kernel = mhc_post_combine_norm.compile(
            runtime=self.runtime, D=V41.hidden
        )
        self.collapse_kernel = mhc_collapse.compile(runtime=self.runtime, D=V41.hidden)
        self.mean_kernel = mhc_mean_packed.compile(runtime=self.runtime, D=V41.hidden)
        self.stats_kernel = mhc_reduce_stats.compile(
            runtime=self.runtime, D=V41.hidden, RMS_EPS=self.rms_eps
        )
        self.batched_stats_kernel = mhc_reduce_stats_batched.compile(
            runtime=self.runtime, D=V41.hidden, RMS_EPS=self.rms_eps
        )
        self.stats_post_kernel = mhc_stats_post.compile(
            runtime=self.runtime, D=V41.hidden, RMS_EPS=self.rms_eps
        )
        self._rings = {}

    @staticmethod
    def k_splits(m):
        tiles = max(1, (m + MHC.BM - 1) // MHC.BM)
        return min(V41.mhc_width // MHC.PK, max(1, MHC.GROUPS // tiles))

    @staticmethod
    def project_geometry(m):
        """Return the row tile, padded rows and original FP32 K partition.

        Set DSV41_MHC_PROJECT_BM64=1 before constructing the operator or its
        workspaces. The opt-in changes only M9..64; all other shapes retain
        BM128. K splits stay independent of the selected row tile so FP32
        accumulation order is unchanged.
        """
        compact = os.environ.get("DSV41_MHC_PROJECT_BM64", "0") == "1"
        bm = 64 if compact and 9 <= m <= 64 else MHC.BM
        return bm, (m + bm - 1) // bm * bm, MHC.k_splits(m)

    @staticmethod
    def workspace(residual):
        m, device = _residual(residual)
        _, rows, splits = MHC.project_geometry(m)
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

    def _stats_workspace(self, residual, fn, scale, base, workspace):
        m, device = _residual(residual)
        check_tensor(residual, torch.bfloat16, (m, 4, V41.hidden), device, "residual")
        check_tensor(fn, torch.float32, (24, V41.mhc_width), device, "fn")
        check_tensor(scale, torch.float32, (3,), device, "scale")
        check_tensor(base, torch.float32, (24,), device, "base")
        workspace = self.workspace(residual) if workspace is None else workspace
        projection, triplet, squares = workspace
        _, rows, splits = self.project_geometry(m)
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
        return workspace

    def stats(self, residual, fn, scale, base, *, workspace=None):
        """FP32 projection + RMS + pre/post/20-step Sinkhorn, all AscendFlow.

        Keep caller-owned workspace, inputs and operator alive with the Graph.
        """
        workspace = self._stats_workspace(residual, fn, scale, base, workspace)
        projection, triplet, squares = workspace
        m = residual.shape[0]
        if m == 0:
            return triplet
        self._project(residual, fn, projection, squares)
        stats = self.batched_stats_kernel if m >= 128 else self.stats_kernel
        stats(
            Projection=projection,
            SquareSum=squares,
            Scale=scale,
            Base=base,
            Pre=triplet.pre,
            Post=triplet.post,
            Comb=triplet.comb,
        )
        return triplet

    def stats_post(self, x, residual, fn, scale, base, *, workspace=None, out=None):
        """Projection then fused statistics/post without cross-core barriers.

        Each hidden-dimension tile recomputes the tiny triplet independently.
        A unique tile publishes each triplet row; all BF16 state tiles are disjoint.
        """
        workspace = self._stats_workspace(residual, fn, scale, base, workspace)
        m, device = _residual(residual)
        check_tensor(x, torch.bfloat16, (m, V41.hidden), device, "x")
        out = torch.empty_like(residual) if out is None else out
        check_tensor(out, torch.bfloat16, (m, 4, V41.hidden), device, "out")
        projection, triplet, squares = workspace
        require_disjoint(
            (projection, squares, *triplet, out), (x, residual, fn, scale, base)
        )
        if m:
            self._project(residual, fn, projection, squares)
            self.stats_post_kernel(
                Projection=projection,
                SquareSum=squares,
                Scale=scale,
                Base=base,
                X=x,
                Residual=residual,
                Pre=triplet.pre,
                Post=triplet.post,
                Comb=triplet.comb,
                Out=out,
            )
        return out, triplet

    def _project(self, residual, fn, projection, squares):
        if residual.shape[0] == 0:
            return
        if residual.shape[0] <= 8:
            self.vector_project_kernel(
                Residual=residual.view(residual.shape[0], V41.mhc_width),
                Fn=fn,
                Projection=projection,
                SquareSum=squares,
            )
            return
        # The generic runtime binds scalars per shape. Own the static rings
        # here so changing M does not retain another 40 MiB arena each time.
        bm, _, _ = self.project_geometry(residual.shape[0])
        kernel = self.compact_project_kernel if bm == 64 else self.project_kernel
        if kernel is None:
            raise RuntimeError("set DSV41_MHC_PROJECT_BM64 before constructing MHC")
        stream = torch.npu.current_stream(residual.device)
        key = (int(stream.npu_stream), bm)
        if key not in self._rings:
            shape = (self.GROUPS, self.SLOTS, bm)
            self._rings[key] = (
                torch.empty(
                    (*shape, self.PK),
                    dtype=torch.float32,
                    device=residual.device,
                ),
                torch.empty((*shape, 32), dtype=torch.float32, device=residual.device),
            )
        inputs, products = self._rings[key]
        kernel(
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

    def post_combine(
        self, x, residual, pre, post, comb, norm_weight, *, updated=None, out=None
    ):
        """Materialize post and the next connection's normalized input together."""
        m, device = _residual(residual)
        for value, dtype, shape, name in (
            (x, torch.bfloat16, (m, V41.hidden), "x"),
            (pre, torch.float32, (m, 4), "pre"),
            (post, torch.float32, (m, 4), "post"),
            (comb, torch.float32, (m, 4, 4), "comb"),
            (norm_weight, torch.float32, (V41.hidden,), "norm_weight"),
        ):
            check_tensor(value, dtype, shape, device, name)
        updated = torch.empty_like(residual) if updated is None else updated
        out = x.new_empty((m, V41.hidden)) if out is None else out
        check_tensor(updated, torch.bfloat16, (m, 4, V41.hidden), device, "updated")
        check_tensor(out, torch.bfloat16, (m, V41.hidden), device, "out")
        require_disjoint((updated, out), (x, residual, pre, post, comb, norm_weight))
        if m:
            self.post_combine_kernel(
                X=x,
                Residual=residual,
                Pre=pre,
                Post=post,
                Comb=comb.view(m, 16),
                NormWeight=norm_weight,
                Updated=updated,
                Out=out,
            )
        return updated, out

    def mean_packed(self, residual, packed, column):
        """Write one capture, preserving the other two packed columns."""
        m, device = _residual(residual)
        if type(column) is not int or column not in (0, 1, 2):
            raise ValueError("DSpark capture column must be 0, 1 or 2")
        check_tensor(residual, torch.bfloat16, (m, 4, V41.hidden), device, "residual")
        check_tensor(packed, torch.bfloat16, (m, 3 * V41.hidden), device, "packed")
        require_disjoint((packed,), (residual,))
        if m:
            self.mean_kernel(Residual=residual, Packed=packed, Column=column)
        return packed[:, column * V41.hidden : (column + 1) * V41.hidden]

    def collapse(self, residual, last_pre, *, out=None):
        """BF16 head state -> BF16 rows with FP32 accumulation; norm is separate."""
        if residual.device.type != "npu":
            raise ValueError("head residual must reside on an NPU")
        if residual.ndim == 2 and residual.shape[1] == V41.mhc_width:
            residual = residual.view(-1, 4, V41.hidden)
        m, device = residual.shape[0], residual.device
        check_tensor(residual, torch.bfloat16, (m, 4, V41.hidden), device, "residual")
        check_tensor(last_pre, torch.float32, (m, 4), device, "last_pre")
        out = (
            torch.empty((m, V41.hidden), dtype=torch.bfloat16, device=device)
            if out is None
            else out
        )
        check_tensor(out, torch.bfloat16, (m, V41.hidden), device, "out")
        require_disjoint((out,), (residual, last_pre))
        if m:
            self.collapse_kernel(Residual=residual, PreviousPre=last_pre, Out=out)
        return out
