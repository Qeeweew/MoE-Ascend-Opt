"""Causal C0/C1/C2 and noncausal DSpark attention over paged BF16 KV."""

from __future__ import annotations

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.ascendflow_ops.sparse_attention import sparse_mla
from deepseek_v4_1_kernels.ascendflow_ops.swa import draft_swa, swa_mla
from deepseek_v4_1_kernels.runtime.native import (
    check_tensor as _tensor,
)


def _empty_attention(kernel, q, out):
    spec = next(t for t in kernel.metadata["tensors"] if t["name"] == "q")
    if (
        q.ndim != 3
        or tuple(q.shape[1:]) != tuple(spec["shape"][1:])
        or q.dtype != torch.bfloat16
        or not q.is_contiguous()
        or q.device.type != "npu"
    ):
        raise ValueError("empty Q must match the artifact's BF16 [0,H,D] NPU layout")
    _tensor(out, q.dtype, q.shape, q.device, "output")
    return out


def _head_geometry(heads):
    if heads not in (16, 32, 64):
        raise ValueError("V4.1 attention requires 16, 32 or 64 local heads (TP4/2/1)")
    return {"H": heads, "BM": heads, "VR": min(16, heads // 2)}


class WindowAttention:
    """BF16 causal C0/SWA128, FP32 sink/statistics, shared KV, TND queries."""

    def __init__(self, runtime=None, *, heads=64):
        self.kernel = swa_mla.compile(runtime=runtime, **_head_geometry(heads))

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
        if cu_seqlens_q.numel() != block_table.shape[0] + 1:
            raise ValueError("Cu must contain one boundary per request plus the terminal boundary")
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

    def __init__(self, runtime=None, *, ratio=1, window_reuse=False, heads=64):
        if ratio not in {1, 2}:
            raise ValueError("compressed attention ratio must be 1 or 2")
        self.kernel = sparse_mla.compile(
            runtime=runtime, RATIO=ratio, DTYPE="bf16", WINDOW_RING=window_reuse,
            **_head_geometry(heads),
        )
        self.window_reuse = window_reuse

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
        if self.window_reuse and block_table.shape[0] != 1:
            raise ValueError("window reuse requires a single request")
        if any(
            table.ndim != 2 or table.shape[1] < 1
            for table in (block_table, compressed_table)
        ):
            raise ValueError(
                "nonempty attention requires positive original/compressed page-table capacities"
            )
        if cu_seqlens_q.numel() != block_table.shape[0] + 1:
            raise ValueError("Cu must contain one boundary per request plus the terminal boundary")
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
    """BF16 noncausal DSpark attention, directly reading paged KV."""

    def __init__(self, runtime=None, *, capacity=256, heads=64):
        if heads not in (32, 64):
            raise ValueError("draft attention supports 32 or 64 local heads")
        self.kernel = draft_swa.compile(runtime=runtime, S=capacity, H=heads)

    def bind(self, q, kv, table, cu, lengths, sinks, *, out):
        if q.shape[0] == 0:
            _empty_attention(self.kernel, q, out)
            return lambda: None
        if table.ndim != 2 or table.shape[1] < 1 or cu.numel() != table.shape[0] + 1:
            raise ValueError("draft attention requires exact request boundaries and a positive page table")
        return self.kernel.bind(
            q=q,
            kv=kv,
            table=table,
            cu=cu,
            lengths=lengths,
            sinks=sinks,
            out=out,
        )

    def __call__(self, q, kv, table, cu, lengths, sinks, *, out=None):
        out = torch.empty_like(q) if out is None else out
        self.bind(q, kv, table, cu, lengths, sinks, out=out)()
        return out
