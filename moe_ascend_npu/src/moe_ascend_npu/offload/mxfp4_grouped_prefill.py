"""Streaming Prefill Co-Residency for native MXFP4 using 1C2V grouped_gemm_mxfp4."""

from __future__ import annotations

import math

import torch
import torch_npu  # noqa: F401

from .expert_cache import mxfp4_packed_layout
from .grouped_prefill_base import GroupedPrefillExecutionBase
from .native import load_library
from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import (
    NativeOperator,
    load_library as load_dsv41_library,
)


def mxfp4_quant_gmm_workspace_elements(
    dsv41_lib,
    hidden: int,
    intermediate: int,
    device_index: int,
) -> int:
    """Exact FP16 workspace elements required by ``dsv41.quant_gmm`` across BM=16/128/256.

    Mirrors ``quant_gemm/common/bridge.h`` + ``mxfp4_grouped/tiling.h``.
    """
    cores = int(dsv41_lib.quant_gmm_cores(int(device_index)))
    pad_elems = (16 * 1024) // 2
    budget_bytes = 1024 * 1024
    max_per_core = 0
    for k, n in ((hidden, 2 * intermediate), (intermediate, hidden)):
        for bm in (16, 128, 256):
            g = dsv41_lib.quant_gmm_geometry(int(k), int(n), int(bm))
            panel_elems = int(g[4]) * int(g[3])  # STEP_K * BN
            panel_bytes = panel_elems * 2
            if bm == 16:
                sync_batch = 1
                while sync_batch * 2 <= 8 and (sync_batch * 2) * panel_bytes <= budget_bytes:
                    sync_batch *= 2
            else:
                sync_batch = 2
            max_per_core = max(max_per_core, 2 * sync_batch * panel_elems + pad_elems)
    return cores * max_per_core


def _view_mxfp4_panels(segs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    w13p, w13s, w2p, w2s = segs
    return (w13p.view(torch.int32), w13s, w2p.view(torch.int32), w2s)


class MXFP4GroupedPrefillOps(NativeOperator):
    """Operator facade for 1C2V MXFP4 grouped streaming prefill & co-residency."""

    def __init__(
        self,
        hidden: int,
        intermediate: int,
        *,
        device: str | torch.device = "npu:0",
        limit: float = 10.0,
        library_dir=None,
    ):
        from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.elementwise import (
            PackedClippedSwiGLU,
        )

        super().__init__(device)
        self.h = int(hidden)
        self.i = int(intermediate)
        self.limit = float(limit)
        if not math.isfinite(self.limit) or self.limit <= 0.0:
            raise ValueError(f"MXFP4GroupedPrefillOps requires positive SwiGLU limit, got {limit}")
        self.segments = mxfp4_packed_layout(self.h, self.i)
        self.bytes = sum(self.segments)
        self.library = load_library(library_dir)
        self.dsv41 = load_dsv41_library()
        self.gmm_cores = int(self.dsv41.quant_gmm_cores(self.device.index))
        self.activation_op = PackedClippedSwiGLU(
            dimension=self.i, limit=self.limit, dtype="f16", prefix=True
        )

    def allocate(self, packed_slots, tile_rows: int, *, group_size: int = 1):
        return MXFP4GroupedPrefillExecution(
            self, packed_slots, tile_rows, group_size=group_size
        )


class MXFP4GroupedPrefillExecution(GroupedPrefillExecutionBase):
    """Reusable 1C2V MXFP4 tile execution sharing ``GroupedPrefillExecutionBase``."""

    def __init__(
        self,
        ops: MXFP4GroupedPrefillOps,
        packed_slots,
        tile_rows: int,
        *,
        group_size: int = 1,
    ):
        dev = ops.device
        with torch.npu.device(dev):
            self._init_grouped_base(
                ops, packed_slots, tile_rows, group_size, ops.segments, _view_mxfp4_panels
            )
            ws_elems = mxfp4_quant_gmm_workspace_elements(ops.dsv41, ops.h, ops.i, dev.index)
            self.workspace = torch.empty(ws_elems, dtype=torch.float16, device=dev)
            self.x_bf16 = torch.empty((self.tile, ops.h), dtype=torch.bfloat16, device=dev)
            self.x_f16 = torch.empty((self.tile, ops.h), dtype=torch.float16, device=dev)
            self.gu_f16 = torch.empty((self.tile, 2 * ops.i), dtype=torch.float16, device=dev)
            self.mid_f16 = torch.empty((self.tile, ops.i), dtype=torch.float16, device=dev)
            self.y_f16 = torch.empty((self.tile, ops.h), dtype=torch.float16, device=dev)
            self.y_bf16 = torch.empty((self.tile, ops.h), dtype=torch.bfloat16, device=dev)

            p = self.panels[0]
            plan1 = self.meta[1]
            for bm in (16, 128, 256):
                ops.dsv41.prepare_quant_gmm(
                    self.x_f16[:1], p[0], p[1], plan1, self.gu_f16[:1], self.workspace, bm
                )
                ops.dsv41.prepare_quant_gmm(
                    self.mid_f16[:1], p[2], p[3], plan1, self.y_f16[:1], self.workspace, bm
                )
            ops.activation_op.bind(self.gu_f16, out=self.mid_f16, rows=plan1[1:2])

    @property
    def workspace_bytes(self) -> int:
        own = (self.workspace, self.x_bf16, self.x_f16, self.gu_f16, self.mid_f16, self.y_f16, self.y_bf16)
        return self._base_workspace_bytes() + sum(t.nbytes for t in own)

    def _select_bm(self, k: int, n: int, rows: int, tile_entries) -> int:
        active = max(1, len(tile_entries))
        bound = max((cnt for _, _, cnt in tile_entries), default=rows)
        return int(
            self.ops.dsv41.quant_gmm_select(
                int(k), int(n), int(rows), float(rows) / active, int(bound), int(self.ops.gmm_cores)
            )
        )

    def _run_tile(
        self,
        panels,
        plan,
        offset,
        rows,
        tile_entries,
        act_inputs,
        packed_order,
        packed_tokens,
        packed_scales,
        packed_weights,
        weights,
        output,
    ) -> None:
        del packed_scales
        w13_p, w13_s, w2_p, w2_s = panels
        ops = self.ops
        dsv41 = ops.dsv41
        g_bf16 = self.x_bf16[:rows]
        ops.library.mxfp4_gather(act_inputs, packed_order, g_bf16, offset)
        x_f16 = self.x_f16[:rows]
        x_f16.copy_(g_bf16)

        gu_slice = self.gu_f16[:rows]
        dsv41.quant_gmm(
            x_f16, w13_p, w13_s, plan, gu_slice, self.workspace,
            self._select_bm(ops.h, 2 * ops.i, rows, tile_entries),
        )
        mid_slice = self.mid_f16[:rows]
        ops.activation_op(self.gu_f16, out=self.mid_f16, rows=plan[1:2])

        y_f16 = self.y_f16[:rows]
        dsv41.quant_gmm(
            mid_slice, w2_p, w2_s, plan, y_f16, self.workspace,
            self._select_bm(ops.i, ops.h, rows, tile_entries),
        )
        if len(tile_entries) == 1:
            y_bf16 = self.y_bf16[:rows]
            y_bf16.copy_(y_f16)
            ops.library.mxfp4_scatter(y_bf16, packed_order, weights, output, offset)
        else:
            weighted = y_f16 * packed_weights[offset : offset + rows].unsqueeze(1)
            output.index_add_(0, packed_tokens[offset : offset + rows], weighted)
