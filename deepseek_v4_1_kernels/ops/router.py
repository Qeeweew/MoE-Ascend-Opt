"""V4.1 ungrouped sqrtsoftplus routing:384/top6 and DSpark128/top3."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.paths import native_library_path
from deepseek_v4_1_kernels.runtime.native import (
    NativeOperator,
    load_library,
    overlaps,
    record_inputs,
)


class RoutingPlan(NamedTuple):
    ids: torch.Tensor
    weights: torch.Tensor
    counts: torch.Tensor
    offsets: torch.Tensor
    order: torch.Tensor


class RoutingWorkspace(NamedTuple):
    counts: torch.Tensor
    ranks: torch.Tensor
    fragments: torch.Tensor


class GroupedRouting(NamedTuple):
    ids: torch.Tensor
    weights: torch.Tensor
    counts: torch.Tensor
    offsets: torch.Tensor
    order: torch.Tensor
    metadata: torch.Tensor


class Router(NativeOperator):
    def __init__(self, *, device="npu:0", library_dir=None):
        super().__init__(device)
        self._library = load_library(native_library_path(directory=library_dir))
        self._launch = self._library.router
        self._last = ()

    def __call__(
        self,
        logits,
        correction_bias=None,
        *,
        factor=1.5,
        valid_rows=None,
        dp_counts=None,
        dp_stride=None,
        alternate_bias=None,
        image_mask=None,
        ids_out=None,
        weights_out=None,
        plan=False,
        workspace=None,
        counts_out=None,
        offsets_out=None,
        order_out=None,
        metadata_out=None,
    ):
        """Return (INT32 expert IDs, FP32 weights), ordered by rank descending.

        Finite logits/bias only; equal ranks have unspecified order.
        Bias affects selection only.
        Weights normalize bias-free sqrtsoftplus scores by sum+1e-20, then factor.
        factor=1 retains output scaling for the caller. valid_rows is a device
        INT32 scalar; padding produces ids=-1 and weights=0.
        For MAX_LEN attention DP, supply dp_counts (device INT32/INT64 vector)
        and dp_stride instead. Rank r owns [r*stride, r*stride+counts[r]);
        holes never enter expert counts, buckets or GEMM metadata.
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
        if dp_counts is not None:
            if valid_rows is not None or not isinstance(dp_stride, int) or dp_stride <= 0:
                raise ValueError("DP counts require a positive stride and no valid prefix")
            if dp_counts.dtype not in (torch.int32, torch.int64) or dp_counts.ndim != 1:
                raise ValueError("DP counts require an INT32/INT64 vector")
            self._check(dp_counts, dp_counts.dtype, name="dp_counts")
            if dp_counts.numel() * dp_stride != m or m > 2**31 - 1:
                raise ValueError("DP chunk geometry differs from router rows")
            valid_rows = torch.cat((dp_counts.new_full((1,), -dp_stride, dtype=torch.int32), dp_counts.int()))
        elif dp_stride is not None:
            raise ValueError("DP stride requires DP counts")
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
            for src in (
                logits,
                correction_bias,
                valid_rows,
                alternate_bias,
                image_mask,
            ):
                if overlaps(dst, src):
                    raise ValueError("router output aliases input")
        if overlaps(ids_out, weights_out):
            raise ValueError("router outputs overlap")
        if metadata_out is not None:
            if not plan:
                raise ValueError("use Router.grouped for grouped GEMM metadata")
            self._check(metadata_out, torch.int64, (4 * (e + 1),), "metadata")
        if plan:
            from deepseek_v4_1_kernels.runtime.native import require_disjoint

            workspace = self.workspace(logits) if workspace is None else workspace
            self._check(workspace.counts, torch.int32, (self.cores, e), "core_counts")
            self._check(workspace.ranks, torch.int32, (m, k), "local_ranks")
            self._check(
                workspace.fragments,
                torch.int64,
                (m * k + 15 * self.cores * e,),
                "fragments",
            )
            counts_out = (
                logits.new_empty((e,), dtype=torch.int32)
                if counts_out is None
                else counts_out
            )
            offsets_out = (
                logits.new_empty((e + 1,), dtype=torch.int64)
                if offsets_out is None
                else offsets_out
            )
            order_out = (
                logits.new_empty((m * k,), dtype=torch.int64)
                if order_out is None
                else order_out
            )
            self._check(counts_out, torch.int32, (e,), "counts")
            self._check(offsets_out, torch.int64, (e + 1,), "offsets")
            self._check(order_out, torch.int64, (m * k,), "order")
            require_disjoint(
                (
                    ids_out,
                    weights_out,
                    counts_out,
                    offsets_out,
                    order_out,
                    metadata_out,
                    *workspace,
                ),
                (logits, correction_bias, valid_rows, alternate_bias, image_mask),
            )
            launch = self._library.router_plan
            stream = torch.npu.current_stream(self.device)
            args = (
                logits,
                correction_bias,
                ids_out,
                weights_out,
                valid_rows,
                alternate_bias,
                image_mask,
                *workspace,
                counts_out,
                offsets_out,
                order_out,
                metadata_out,
            )
            record_inputs(self, args, stream)

            with torch.npu.device(self.device):
                launch(
                    self.cores,
                    logits,
                    correction_bias,
                    ids_out,
                    weights_out,
                    valid_rows,
                    m,
                    e,
                    factor,
                    alternate_bias,
                    image_mask,
                    *(v for v in workspace),
                    counts_out,
                    offsets_out,
                    order_out,
                    *((metadata_out,) if metadata_out is not None else ()),
                )
            return RoutingPlan(ids_out, weights_out, counts_out, offsets_out, order_out)
        stream = torch.npu.current_stream(self.device)
        record_inputs(
            self,
            (
                logits,
                correction_bias,
                valid_rows,
                alternate_bias,
                image_mask,
                ids_out,
                weights_out,
            ),
            stream,
        )
        if m:
            launch = self._launch
            extra = ()
            if alternate_bias is not None:
                launch = self._library.router_vl
                extra = (alternate_bias, image_mask)
            with torch.npu.device(self.device):
                launch(
                    self.cores,
                    logits,
                    correction_bias,
                    ids_out,
                    weights_out,
                    valid_rows,
                    m,
                    e,
                    factor,
                    *extra,
                )
        return ids_out, weights_out

    def workspace(self, logits):
        m, e = logits.shape
        k = 6 if e == 384 else 3
        if m * k + 15 * self.cores * e > 2**31 - 1:
            raise ValueError("routing workspace exceeds INT32 offset range")
        return RoutingWorkspace(
            logits.new_empty((self.cores, e), dtype=torch.int32),
            logits.new_empty((m, k), dtype=torch.int32),
            logits.new_empty((m * k + 15 * self.cores * e,), dtype=torch.int64),
        )

    def route(self, logits, correction_bias=None, **kwargs):
        """Top-k, normalized weights, counts and stable expert buckets; no sort."""
        return self(logits, correction_bias, plan=True, **kwargs)

    def grouped(self, logits, correction_bias=None, *, metadata_out=None, **kwargs):
        """Top-k + stable buckets + GEMM metadata, without an AICPU task.

        Rows here are the tokens routed by this call. With EP communication,
        the receive-side dispatcher must produce metadata for its actual rows;
        pre-dispatch counts must not be reused after receiving remote tokens.
        """
        self._check(logits, torch.float32, name="logits")
        if logits.ndim != 2 or logits.shape[1] not in (128, 384):
            raise ValueError("logits must be [M,384] or [M,128]")
        if metadata_out is None:
            metadata_out = logits.new_empty(
                (4 * (logits.shape[1] + 1),), dtype=torch.int64
            )
        result = self.route(
            logits, correction_bias, metadata_out=metadata_out, **kwargs
        )
        return GroupedRouting(*result, metadata_out)
