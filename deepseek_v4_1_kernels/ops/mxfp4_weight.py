"""Startup NPU repack from compressed checkpoint shards into final P/S2."""

from __future__ import annotations

import numpy as np
import torch

from deepseek_v4_1_kernels.runtime.native import (
    NativeOperator,
    load_library,
    record_inputs,
    require_disjoint,
)


class MXFP4WeightPacker(NativeOperator):
    def __init__(self, k, n, *, panel_k, block_n, device="npu:0"):
        super().__init__(device)
        if (
            k <= 0
            or n <= 0
            or k % 32
            or not 32 <= panel_k <= 512
            or panel_k % 32
            or k % panel_k
            or block_n not in (64, 128)
            or n % block_n
        ):
            raise ValueError(
                "packing requires exact group32 panels and complete N blocks"
            )
        self.k, self.n, self.pk, self.bn = k, n, panel_k, block_n
        self.library = load_library()
        # Tiny shape-dependent UB gather tables; checkpoint bytes stay compressed.
        rank = np.array(
            [0, 1, 2, 3, 4, 5, 6, 7, 0, 15, 14, 13, 12, 11, 10, 9], dtype=np.uint16
        )
        byte = np.arange(256, dtype=np.uint16)
        rank_lut = rank[byte & 15] | (rank[byte >> 4] << 4)
        exponent = np.arange(256, dtype=np.int16)
        scale_lut = np.zeros(256, dtype=np.float16)
        scale_lut[104:144] = np.ldexp(np.ones(40), exponent[104:144] - 128)
        row_bytes = ((panel_k // 2 + 31) // 32) * 32
        count = panel_k // 2 * 8
        at = np.arange(count, dtype=np.uint32)
        source_ids = ((at % 8) * 4 * row_bytes + at // 8) * 2
        at = np.arange(panel_k * 16, dtype=np.uint32)
        row, col = at // 16, at % 16
        out_ids = np.where(
            col < 8, (row % 2 * count + row // 2 * 8 + col) * 2, 0
        ).astype(np.uint32)
        at = np.arange(panel_k // 32 * 32, dtype=np.uint32)
        scale_ids = ((at % 32) * 32 + at // 32) * 2
        tables = np.concatenate(
            (
                rank_lut.view(np.uint8),
                scale_lut.view(np.uint8),
                source_ids.view(np.uint8),
                out_ids.view(np.uint8),
                scale_ids.view(np.uint8),
            )
        )
        self.tables = torch.from_numpy(tables).to(self.device)
        self.codes = torch.empty((n, k // 2), dtype=torch.uint8, device=self.device)
        self.scales = torch.empty((n, k // 32), dtype=torch.uint8, device=self.device)
        self.host_codes = torch.empty(
            self.codes.shape, dtype=torch.uint8, device="cpu", pin_memory=True
        )
        self.host_scales = torch.empty(
            self.scales.shape, dtype=torch.uint8, device="cpu", pin_memory=True
        )

    def __call__(self, codes, scales, *, packed, s2):
        self._check(codes, torch.uint8, (self.n, self.k // 2), "codes")
        self._check(scales, torch.uint8, (self.n, self.k // 32), "scales")
        self._check(packed, torch.int32, (self.n * self.k // 8,), "packed")
        self._check(s2, torch.float16, (self.n * self.k // 32,), "S2")
        require_disjoint((packed, s2), (codes, scales))
        args = (codes, scales, self.tables, packed, s2)
        record_inputs(self, args, torch.npu.current_stream(self.device))
        self.library.mxfp4_pack(self.cores, *args, self.pk, self.bn)

    def load_cpu(self, codes, scales, *, packed, s2):
        """Synchronize before reusing pinned CPU staging; final outputs stay resident.

        Scale validation is on the bounded raw CPU shard, not expanded weights.
        No inference-time call or graph capture is performed by this loader.
        """
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("checkpoint repacking is startup-only")
        for tensor, shape in (
            (codes, self.host_codes.shape),
            (scales, self.host_scales.shape),
        ):
            if (
                tensor.device.type != "cpu"
                or tensor.dtype != torch.uint8
                or tuple(tensor.shape) != tuple(shape)
            ):
                raise ValueError("load_cpu expects raw byte CPU checkpoint shards")
        exponents = scales.numpy()
        if exponents.min() < 104 or exponents.max() > 143:
            raise ValueError("every scale must admit exact finite nonzero FP16 S/2")
        self.host_codes.copy_(codes)
        self.host_scales.copy_(scales)
        self.codes.copy_(self.host_codes, non_blocking=True)
        self.scales.copy_(self.host_scales, non_blocking=True)
        self(self.codes, self.scales, packed=packed, s2=s2)
        torch.npu.current_stream(self.device).synchronize()
