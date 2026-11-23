"""Stream SGLang's compressed G32 panels directly to its INT8 Cube GEMMs."""

import torch

from .native import load_library as load_offload_library

from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import NativeOperator, load_library


class G32PrefillOps(NativeOperator):
    def __init__(self, layout, hidden, intermediate, *, device, limit, library_dir=None):
        super().__init__(device)
        self.h, self.i = hidden, intermediate
        self.library = load_offload_library(library_dir)
        self.submit = self.library.g32_prefill_expert
        self.limit = limit
        product = hidden * intermediate
        expected = (product, product // 32, 8 * intermediate,
                    product // 2, product // 64, 4 * hidden)
        if hidden % 256 or intermediate % 256 or layout != expected:
            raise ValueError("invalid G32 streaming projection geometry or layout")
        self.layout, self.bytes = layout, sum(layout)
        scratch = load_library().int4_g32_a8_scratch
        self.scratch_bytes = max(scratch(hidden, 2 * intermediate, self.device.index),
                                 scratch(intermediate, hidden, self.device.index))

    def allocate(self, slots, tile_rows):
        library = load_library()
        library.precompile_h32_quant(self.h, True, False)
        library.precompile_h32_quant(self.i, True, True)
        library.precompile_int4_g32_a8(self.h, 2 * self.i, True)
        library.precompile_int4_g32_a8(self.i, self.h, True)
        library.precompile_elementwise("swiglu", tile_rows, self.i, self.cores, True, False, True)
        return _ExpertTiles(self, slots, tile_rows)


class _ExpertTiles:
    def __init__(self, ops, slots, tile):
        self.ops = ops
        self.panels = []
        for slot in slots:
            wc, wf, wu, dc, df, du = slot.split(ops.layout)
            self.panels.append((wc[None], wf[None], wu.view(torch.float32)[None],
                                dc[None], df[None], du.view(torch.float32)[None]))
        # Each tile is a compact routing plan containing exactly one expert.
        meta = torch.zeros((tile + 1, 8), device="cpu", dtype=torch.int32)
        meta[:, 0] = 1
        meta[:, 1] = meta[:, 6] = torch.arange(tile + 1, device="cpu")
        self.meta = meta.to(ops.device)
        self.gu = torch.empty((tile, 2 * ops.i), device=ops.device, dtype=torch.bfloat16)
        self.mid = self.gu.new_empty((tile, ops.i))
        self.y = self.gu.new_empty((tile, ops.h))
        self.scratch = slots[0].new_empty(ops.scratch_bytes)
        self.qx = self.y.new_empty((tile, ops.h), dtype=torch.int8)
        self.qmid = self.qx.new_empty((tile, ops.i))
        self.smid = self.y.new_empty(tile, dtype=torch.float32)
        # Byte offsets for SGLang's interleaved H32.
        offsets = torch.arange(ops.i, dtype=torch.int32, device="cpu") * 4
        self.perm = torch.stack((offsets.reshape(-1, 8, 32).transpose(1, 2).reshape(-1),
                                 offsets.reshape(-1, 32, 8).transpose(1, 2).reshape(-1))).to(ops.device)

    @property
    def workspace_bytes(self):
        return sum(t.nbytes for t in (self.meta, self.gu, self.mid, self.y, self.scratch,
                                      self.qx, self.qmid, self.smid, self.perm))

    def run(self, slot, inputs, order, weights, output, first, count):
        qx, route_scales = inputs
        self.ops.submit(qx, route_scales, order, weights, output, self.panels[slot],
                        self.meta, self.perm, self.qx, self.gu, self.mid, self.qmid,
                        self.smid, self.y, self.scratch, first, count, self.ops.limit)
