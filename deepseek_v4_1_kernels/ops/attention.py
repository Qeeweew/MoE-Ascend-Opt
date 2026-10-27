"""Causal C0/C1/C2 and noncausal DSpark attention, with explicit BF16 gather."""

from __future__ import annotations

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.runtime.ascendflow import Operator
from deepseek_v4_1_kernels.runtime.native import (
    check_tensor as _tensor,
)
from deepseek_v4_1_kernels.runtime.native import (
    require_disjoint as _disjoint,
)


class WindowAttention(Operator):
    """BF16 causal C0/SWA128, FP32 sink/statistics, shared KV, TND queries."""

    def __init__(self, runtime, library):
        super().__init__(runtime, library, "swa_mla")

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
        if out is None:
            out = q.new_empty(q.shape)
        if q.shape[0] == 0:
            return self._empty_attention(q, out)
        if block_table.ndim != 2 or block_table.shape[1] < 1:
            raise ValueError("nonempty attention requires a positive page-table capacity")
        self.kernel(
            q=q,
            kv=kv,
            block_table=block_table,
            cu_seqlens_q=cu_seqlens_q,
            seqused_kv=lengths,
            window_lengths=window_lengths,
            sinks=sinks,
            attention_out=out,
        )
        return out


class SparseAttention(Operator):
    """BF16 C1/C2 + SWA128, joint softmax with one FP32 sink per head.

    The compiled ratio is fixed. This API never substitutes C0 for missing
    compressed inputs; all thirteen source tensors remain explicit.
    """

    def __init__(self, runtime, library):
        super().__init__(runtime, library, "sparse_mla")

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
        if out is None:
            out = q.new_empty(q.shape)
        if q.shape[0] == 0:
            return self._empty_attention(q, out)
        if any(table.ndim != 2 or table.shape[1] < 1 for table in (block_table, compressed_table)):
            raise ValueError("nonempty attention requires positive original/compressed page-table capacities")
        self.kernel(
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
        return out


class DraftAttention(Operator):
    """BF16 noncausal DSpark window; sink counts once, zero output for padding."""

    def __init__(self, runtime, library):
        super().__init__(runtime, library, "draft_swa")

    def __call__(self, q, window, cu, visible_counts, sinks, *, out=None):
        if out is None:
            out = torch.empty_like(q)
        if q.shape[0] == 0:
            return self._empty_attention(q, out)
        self.kernel(
            q=q,
            window=window,
            cu=cu,
            visible_counts=visible_counts,
            sinks=sinks,
            out=out,
        )
        return out


class DraftWindow(Operator):
    """Drop-in gather contract with explicit precompiled AF library.

    Empty batch returns persistent empty tensors without loading or launching a
    kernel. Nonempty shapes are checked against the compiled artifact by AF.
    """

    def __init__(self, runtime, batch, *, capacity=256, library=None, device="npu:0"):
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
            if library is None:
                raise ValueError("explicit precompiled AF gather library required")
            super().__init__(runtime, library, "draft_window")

    def gather(self, kv, table, cu, lengths):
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
            self.kernel(
                kv=kv,
                table=table,
                cu=cu,
                lengths=lengths,
                window=self.window,
                visible=self.visible,
            )
        return self.window, self.visible
