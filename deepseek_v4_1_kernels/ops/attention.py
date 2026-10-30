"""Causal C0/C1/C2 and noncausal DSpark attention, with explicit BF16 gather."""

from __future__ import annotations

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.ascendflow_ops.draft_window import draft_window
from deepseek_v4_1_kernels.ascendflow_ops.sparse_attention import sparse_mla
from deepseek_v4_1_kernels.ascendflow_ops.swa import draft_swa, swa_mla
from deepseek_v4_1_kernels.runtime.native import (
    check_tensor as _tensor,
)
from deepseek_v4_1_kernels.runtime.native import (
    require_disjoint as _disjoint,
)


def _empty_attention(kernel, q, out):
    spec = next(t for t in kernel.metadata["tensors"] if t["name"] == "q")
    if (
        q.ndim != 3
        or tuple(q.shape[1:]) != tuple(spec["shape"][1:])
        or q.dtype != torch.bfloat16
        or not q.is_contiguous()
        or q.device.type != "npu"
        or q.device.index != 0
    ):
        raise ValueError("empty Q must match the artifact's BF16 [0,H,D] NPU-0 layout")
    _tensor(out, q.dtype, q.shape, q.device, "output")
    return out


class WindowAttention:
    """BF16 causal C0/SWA128, FP32 sink/statistics, shared KV, TND queries."""

    def __init__(self, runtime=None, *, batch=1, tokens=6):
        self.kernel = swa_mla.compile(runtime=runtime, B=batch, T=tokens)

    def bind(
        self,
        q,
        kv,
        block_table,
        cu_seqlens_q,
        lengths,
        sinks,
        window_lengths,
        *,
        out,
    ):
        if q.shape[0] == 0:
            _empty_attention(self.kernel, q, out)
            return lambda: None
        if block_table.ndim != 2 or block_table.shape[1] < 1:
            raise ValueError(
                "nonempty attention requires a positive page-table capacity"
            )
        return self.kernel.bind(
            q=q,
            kv=kv,
            block_table=block_table,
            cu_seqlens_q=cu_seqlens_q,
            seqused_kv=lengths,
            window_lengths=window_lengths,
            sinks=sinks,
            attention_out=out,
        )

    def __call__(
        self,
        q,
        kv,
        block_table,
        cu_seqlens_q,
        lengths,
        sinks,
        window_lengths,
        *,
        out=None,
    ):
        out = q.new_empty(q.shape) if out is None else out
        self.bind(
            q, kv, block_table, cu_seqlens_q, lengths, sinks, window_lengths, out=out
        )()
        return out


class SparseAttention:
    """BF16 C1/C2 + SWA128, joint softmax with one FP32 sink per head.

    The compiled ratio is fixed. This API never substitutes C0 for missing
    compressed inputs; all thirteen source tensors remain explicit.
    """

    def __init__(self, runtime=None, *, batch=1, tokens=6, ratio=1):
        if ratio not in {1, 2}:
            raise ValueError("compressed attention ratio must be 1 or 2")
        self.kernel = sparse_mla.compile(
            runtime=runtime, B=batch, T=tokens, RATIO=ratio, DTYPE="bf16"
        )

    def bind(
        self,
        q,
        kv,
        compressed_kv,
        indices,
        block_table,
        compressed_table,
        cu_seqlens_q,
        lengths,
        compressed_lengths,
        residual,
        window_lengths,
        sinks,
        *,
        out,
    ):
        if q.shape[0] == 0:
            _empty_attention(self.kernel, q, out)
            return lambda: None
        if any(
            table.ndim != 2 or table.shape[1] < 1
            for table in (block_table, compressed_table)
        ):
            raise ValueError(
                "nonempty attention requires positive original/compressed page-table capacities"
            )
        return self.kernel.bind(
            q=q,
            ori_kv=kv,
            cmp_kv=compressed_kv,
            cmp_sparse_indices=indices,
            ori_block_table=block_table,
            cmp_block_table=compressed_table,
            cu_seqlens_q=cu_seqlens_q,
            seqused_ori_kv=lengths,
            seqused_cmp_kv=compressed_lengths,
            cmp_residual_kv=residual,
            ori_topk_length=window_lengths,
            sinks=sinks,
            attention_out=out,
        )

    def __call__(
        self,
        q,
        kv,
        compressed_kv,
        indices,
        block_table,
        compressed_table,
        cu_seqlens_q,
        lengths,
        compressed_lengths,
        residual,
        window_lengths,
        sinks,
        *,
        out=None,
    ):
        out = q.new_empty(q.shape) if out is None else out
        self.bind(
            q,
            kv,
            compressed_kv,
            indices,
            block_table,
            compressed_table,
            cu_seqlens_q,
            lengths,
            compressed_lengths,
            residual,
            window_lengths,
            sinks,
            out=out,
        )()
        return out


class DraftAttention:
    """BF16 noncausal DSpark window; sink counts once, zero output for padding."""

    def __init__(self, runtime=None, *, batch=1, tokens=6, capacity=256):
        self.kernel = draft_swa.compile(runtime=runtime, B=batch, T=tokens, S=capacity)

    def bind(self, q, window, cu, visible_counts, sinks, *, out):
        if q.shape[0] == 0:
            _empty_attention(self.kernel, q, out)
            return lambda: None
        return self.kernel.bind(
            q=q,
            window=window,
            cu=cu,
            visible_counts=visible_counts,
            sinks=sinks,
            out=out,
        )

    def __call__(self, q, window, cu, visible_counts, sinks, *, out=None):
        out = torch.empty_like(q) if out is None else out
        self.bind(q, window, cu, visible_counts, sinks, out=out)()
        return out


class DraftWindow:
    """BF16 window gather with persistent outputs, prepared before capture."""

    def __init__(self, runtime=None, batch=1, *, capacity=256, device="npu:0"):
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
        if batch:
            self.kernel = draft_window.compile(runtime=runtime, B=batch, S=capacity)

    def bind(self, kv, table, cu, lengths):
        if kv.ndim != 4 or tuple(kv.shape[1:]) != (128, 1, 512):
            raise ValueError("KV must be BF16[pages,128,1,512]")
        _tensor(kv, torch.bfloat16, kv.shape, self.device, "kv")
        if table.ndim != 2 or table.shape[0] != self.batch or table.shape[1] == 0:
            raise ValueError("table must be INT32[batch,positive capacity]")
        _tensor(table, torch.int32, table.shape, self.device, "table")
        _tensor(cu, torch.int32, (self.batch + 1,), self.device, "cu")
        _tensor(lengths, torch.int32, (self.batch,), self.device, "lengths")
        _disjoint((self.window, self.visible), (kv, table, cu, lengths))
        if self.batch:
            return self.kernel.bind(
                kv=kv,
                table=table,
                cu=cu,
                lengths=lengths,
                window=self.window,
                visible=self.visible,
            )
        return lambda: None

    def gather(self, kv, table, cu, lengths):
        self.bind(kv, table, cu, lengths)()
        return self.window, self.visible
