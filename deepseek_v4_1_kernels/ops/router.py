"""V4.1 ungrouped sqrtsoftplus routing:384/top6 and DSpark128/top3."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.paths import native_library_path
from deepseek_v4_1_kernels.runtime.native import (
    NativeOperator,
    load_library,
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
        _grouped=False,
    ):
        values = self._library.router(
            logits,
            correction_bias,
            factor,
            valid_rows,
            dp_counts,
            dp_stride or 0,
            alternate_bias,
            image_mask,
            plan,
            _grouped,
            [] if workspace is None else list(workspace),
            ids_out,
            weights_out,
            counts_out,
            offsets_out,
            order_out,
            metadata_out,
        )
        if _grouped:
            return GroupedRouting(*values)
        return RoutingPlan(*values[:5]) if plan else tuple(values)

    def workspace(self, logits):
        return RoutingWorkspace(*self._library.router_workspace(logits))

    def route(self, logits, correction_bias=None, **kwargs):
        """Top-k, normalized weights, counts and stable expert buckets."""
        return self(logits, correction_bias, plan=True, **kwargs)

    def grouped(self, logits, correction_bias=None, *, metadata_out=None, **kwargs):
        """Top-k + stable buckets + GEMM metadata, without an AICPU task."""
        return self(
            logits,
            correction_bias,
            plan=True,
            _grouped=True,
            metadata_out=metadata_out,
            **kwargs,
        )
