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

    def bind(self, logits, correction_bias=None, *, plan=False, grouped=False, **kwargs):
        """Allocate and prepare before capture; returned callable owns stable outputs."""
        from functools import partial
        topk = kwargs.get("topk") or (6 if logits.shape[1] == 384 else 3 if logits.shape[1] == 128 else 0)
        if topk <= 0:
            raise ValueError("specify topk for this expert count")
        kwargs.setdefault("ids_out", logits.new_empty((logits.shape[0], topk), dtype=torch.int32))
        kwargs.setdefault("weights_out", logits.new_empty((logits.shape[0], topk)))
        if plan:
            kwargs.setdefault("workspace", self.workspace(logits, topk=topk))
            kwargs.setdefault("counts_out", logits.new_empty(logits.shape[1], dtype=torch.int32))
            kwargs.setdefault("offsets_out", logits.new_empty(logits.shape[1] + 1, dtype=torch.int64))
            kwargs.setdefault("order_out", logits.new_empty(logits.shape[0] * topk, dtype=torch.int64))
            if grouped:
                kwargs.setdefault("metadata_out", logits.new_empty(4 * (logits.shape[1] + 1), dtype=torch.int64))
        self(logits, correction_bias, plan=plan, _grouped=grouped, _prepare=True, **kwargs)
        return partial(self, logits, correction_bias, plan=plan, _grouped=grouped, **kwargs)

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
        topk=None,
        _prepare=False,
    ):
        operation = self._library.prepare_router if _prepare else self._library.router
        values = operation(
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
            topk or 0,
        )
        if _grouped:
            return GroupedRouting(*values)
        return RoutingPlan(*values[:5]) if plan else tuple(values)

    def workspace(self, logits, *, topk=None):
        return RoutingWorkspace(*self._library.router_workspace(logits, topk or 0))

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
