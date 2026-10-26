"""V4.1 projected C1/C2 compressor with provisional output and explicit commit.

No framework registration, projection, RoPE or cache write is performed here.
Every layer/source owns its state; callers serialize operations on that state.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch

from deepseek_v4_1_kernels.paths import ROOT
from deepseek_v4_1_kernels.runtime.native import (
    check_tensor,
    load_library,
)
from deepseek_v4_1_kernels.runtime.native import (
    require_disjoint as _disjoint,
)


@cache
def _library(path):
    lib = load_library(path)
    query = getattr(lib, "dsv41_compressor_abi_version", None)
    if query is None:
        raise RuntimeError(
            "compressor library has no ABI version; rebuild compressor (required ABI 2)"
        )
    query.argtypes, query.restype = [], ctypes.c_uint32
    if query() != 2:
        raise RuntimeError(
            "compressor library ABI mismatch; rebuild compressor (required ABI 2)"
        )
    for name, tensors, scalars in (("prepare", 12, 4), ("commit", 11, 3)):
        fn = getattr(lib, "dsv41_compressor_" + name + "_launch")
        fn.argtypes = (
            [ctypes.c_void_p, ctypes.c_uint32]
            + [ctypes.c_void_p] * tensors
            + [ctypes.c_int64] * scalars
        )
        fn.restype = None
    return lib


@dataclass
class CompressorState:
    """pending[slots,2,512] FP32 and committed_lengths[slots] INT64.

    At odd committed length the pending row is the final even-position token's
    (KV, score). At even length its payload is inactive and may retain old data.
    Seed both fields explicitly when restoring a nonempty prefix.
    """

    pending: torch.Tensor
    committed_lengths: torch.Tensor

    @classmethod
    def allocate(cls, slots, *, device="npu:0"):
        if type(slots) is not int or slots < 1:
            raise ValueError("state slot capacity must be positive")
        return cls(
            torch.zeros((slots, 2, 512), dtype=torch.float32, device=device),
            torch.zeros(slots, dtype=torch.int64, device=device),
        )


@dataclass
class Provisional:
    """Token-aligned outputs. positions=-1 excludes incomplete pairs.

    C2 positions are original pair-completion positions (odd); logical compressed
    row is positions//2. rope_positions are pair starts (even), matching SGLang
    and vllm-ascend. Neither is a physical cache slot. Keep all inputs and this
    object alive while a graph using them is alive.
    """

    latent: torch.Tensor
    pooled: torch.Tensor
    positions: torch.Tensor
    rope_positions: torch.Tensor
    starts: torch.Tensor
    kv: torch.Tensor
    scores: torch.Tensor | None
    cu: torch.Tensor
    request_ids: torch.Tensor
    owner: object

    @property
    def completion_positions(self):
        return self.positions


class ProjectedCompressor:
    """D512 C1(BF16 projection) / C2(FP32 projection+score), gamma FP32.

    prepare is read-only with respect to persistent state. commit accepts a
    prefix length per request and publishes only that prefix. No device metadata
    is copied to the host. Cu must be a partition of all T rows, request IDs must
    be unique, and state/output lifetimes are caller-owned across streams/graphs.
    """

    def __init__(self, ratio, gamma, state, *, library=None):
        if ratio not in (1, 2):
            raise ValueError("V4.1 compressor ratio must be 1 or 2")
        if not isinstance(state, CompressorState):
            raise TypeError("state must be CompressorState")
        self.ratio, self.gamma, self.state = ratio, gamma, state
        self.device = gamma.device
        if self.device.type != "npu":
            raise ValueError("compressor requires NPU tensors")
        self.slots = state.committed_lengths.numel()
        check_tensor(gamma, torch.float32, (512,), self.device, "gamma")
        check_tensor(
            state.pending, torch.float32, (self.slots, 2, 512), self.device, "pending"
        )
        check_tensor(
            state.committed_lengths,
            torch.int64,
            (self.slots,),
            self.device,
            "committed_lengths",
        )
        _disjoint((gamma, state.pending, state.committed_lengths))
        self.library_path = Path(
            library or ROOT / "build/native/libdsv41_compressor.so"
        ).resolve()
        self.library = _library(self.library_path)

    def prepare(
        self,
        kv,
        scores,
        cu,
        request_ids,
        *,
        out=None,
        pooled=None,
        positions=None,
        rope_positions=None,
        starts=None,
    ):
        tokens, batches = kv.shape[0], request_ids.numel()
        check_tensor(
            kv,
            torch.bfloat16 if self.ratio == 1 else torch.float32,
            (tokens, 512),
            self.device,
            "projected KV",
        )
        if self.ratio == 1:
            if scores is not None:
                raise ValueError("C1 has no score projection")
        else:
            check_tensor(
                scores, torch.float32, (tokens, 512), self.device, "projected scores"
            )
        check_tensor(cu, torch.int32, (batches + 1,), self.device, "Cu")
        check_tensor(request_ids, torch.int32, (batches,), self.device, "request IDs")
        if batches == 0 and tokens:
            raise ValueError("nonempty projected input needs at least one request")
        if out is None:
            out = torch.empty((tokens, 512), device=self.device, dtype=torch.bfloat16)
        if pooled is None:
            pooled = torch.empty((tokens, 512), device=self.device, dtype=torch.float32)
        if positions is None:
            positions = torch.empty(tokens, device=self.device, dtype=torch.int64)
        if rope_positions is None:
            rope_positions = torch.empty(tokens, device=self.device, dtype=torch.int64)
        if starts is None:
            starts = torch.empty(batches, device=self.device, dtype=torch.int64)
        check_tensor(out, torch.bfloat16, (tokens, 512), self.device, "latent")
        check_tensor(pooled, torch.float32, (tokens, 512), self.device, "pooled FP32")
        check_tensor(positions, torch.int64, (tokens,), self.device, "positions")
        check_tensor(
            rope_positions, torch.int64, (tokens,), self.device, "RoPE source positions"
        )
        check_tensor(starts, torch.int64, (batches,), self.device, "starts")
        tensors = (
            kv,
            scores,
            self.gamma,
            cu,
            request_ids,
            self.state.pending,
            self.state.committed_lengths,
            pooled,
            out,
            positions,
            rope_positions,
            starts,
        )
        _disjoint(tensors)
        if batches:
            stream = torch.npu.current_stream(self.device)
            self.library.dsv41_compressor_prepare_launch(
                stream.npu_stream,
                min(40, max(tokens, batches)),
                *(0 if t is None else t.data_ptr() for t in tensors),
                tokens,
                batches,
                self.slots,
                self.ratio,
            )
            for t in tensors:
                if t is not None:
                    t.record_stream(stream)
        return Provisional(
            out,
            pooled,
            positions,
            rope_positions,
            starts,
            kv,
            scores,
            cu,
            request_ids,
            self,
        )

    def commit(
        self,
        provisional,
        accepted_prefix,
        *,
        positions=None,
        rope_positions=None,
        status=None,
    ):
        """Return accepted_completion_positions[T], accepted_rope_positions[T], status[B].

        status 0=committed, 1=invalid accepted length, 2=stale start snapshot,
        3=invalid request/state ID. An error leaves that request's state untouched
        and masks all its accepted positions. Check statuses at a graph boundary;
        the forward path never synchronizes the device to inspect them.
        """
        if not isinstance(provisional, Provisional) or provisional.owner is not self:
            raise ValueError("provisional result belongs to another compressor")
        p = provisional
        tokens, batches = p.kv.shape[0], p.request_ids.numel()
        check_tensor(
            accepted_prefix, torch.int32, (batches,), self.device, "accepted prefix"
        )
        if positions is None:
            positions = torch.empty(tokens, device=self.device, dtype=torch.int64)
        if rope_positions is None:
            rope_positions = torch.empty(tokens, device=self.device, dtype=torch.int64)
        if status is None:
            status = torch.empty(batches, device=self.device, dtype=torch.int32)
        check_tensor(
            positions, torch.int64, (tokens,), self.device, "accepted positions"
        )
        check_tensor(
            rope_positions,
            torch.int64,
            (tokens,),
            self.device,
            "accepted RoPE source positions",
        )
        check_tensor(status, torch.int32, (batches,), self.device, "commit status")
        tensors = (
            p.kv,
            p.scores,
            p.cu,
            p.request_ids,
            p.starts,
            accepted_prefix,
            self.state.pending,
            self.state.committed_lengths,
            positions,
            rope_positions,
            status,
        )
        _disjoint((*tensors, p.latent, p.pooled, p.positions, p.rope_positions))
        if batches:
            stream = torch.npu.current_stream(self.device)
            self.library.dsv41_compressor_commit_launch(
                stream.npu_stream,
                min(40, batches),
                *(0 if t is None else t.data_ptr() for t in tensors),
                batches,
                self.slots,
                self.ratio,
            )
            for t in tensors:
                if t is not None:
                    t.record_stream(stream)
        return positions, rope_positions, status
