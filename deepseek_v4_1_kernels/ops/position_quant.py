"""910B BF16 tail64 RoPE, Indexer INT8 quantization and paged cache writes.

Build explicitly. No framework patching or inference-time compilation.
"""

from __future__ import annotations

import ctypes as C
import os
from pathlib import Path
from typing import NamedTuple

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.paths import ROOT
from deepseek_v4_1_kernels.runtime.native import NativeOperator, load_library, overlaps


class RopeTables(NamedTuple):
    cos: torch.Tensor
    sin: torch.Tensor
    valid: torch.Tensor
    slots: torch.Tensor | None


class PositionQuant(NativeOperator):
    def __init__(self, *, device="npu:0", library_dir=None):
        super().__init__(device)
        root = Path(
            library_dir or os.environ.get("DSV41_NATIVE_DIR", ROOT / "build/native")
        )
        self._library = load_library((root / "libdsv41_position_quant.so").resolve())
        self._run = self._library.dsv41_position_quant_launch
        self._run.argtypes = (
            [C.c_void_p, C.c_uint32]
            + [C.c_void_p] * 6
            + [C.c_int64, C.c_uint32, C.c_uint32, C.c_uint32, C.c_bool]
        )
        self._run.restype = None
        self._scatter = self._library.dsv41_cache_scatter_launch
        self._scatter.argtypes = (
            [C.c_void_p, C.c_uint32]
            + [C.c_void_p] * 5
            + [C.c_int64, C.c_int64, C.c_uint32, C.c_uint32]
        )
        self._scatter.restype = None
        offsets = torch.cat(
            (
                ((torch.arange(64, dtype=torch.int32) ^ 1) * 4),
                ((torch.arange(64, dtype=torch.int32) // 2) * 4),
            )
        )
        signs = torch.tensor([-1.0, 1.0] * 32, dtype=torch.float32)
        self.tables = torch.cat((offsets, signs.view(torch.int32))).to(self.device)
        self._last = ()

    def _shape(self, x):
        self._check(x, torch.bfloat16, name="x")
        if x.ndim not in (2, 3) or x.shape[-1] not in (128, 512):
            raise ValueError("x must be [M,H,D] or [M,D], D128/512")
        m = x.shape[0]
        h = x.shape[1] if x.ndim == 3 else 1
        return m, h, x.shape[-1]

    def _trig(self, cos, sin, m):
        if (cos is None) != (sin is None):
            raise ValueError("cos and sin must both be supplied")
        if cos is not None:
            self._check(cos, torch.float32, (m, 32), "cos")
            self._check(sin, torch.float32, (m, 32), "sin")

    def _enqueue(self, args, fn):
        stream = torch.npu.current_stream(self.device)
        self._last = tuple(x for x in args if isinstance(x, torch.Tensor)) + (
            self.tables,
        )
        for tensor in self._last:
            tensor.record_stream(stream)
        converted = [x.data_ptr() if isinstance(x, torch.Tensor) else x for x in args]
        with torch.npu.device(self.device):
            fn(int(stream.npu_stream), self.cores, *converted)

    def rope(self, x, cos, sin, *, inverse=False, out=None):
        """Rotate only tail64 adjacent pairs; inverse negates sin (no /mscale).

        cos/sin are compact FP32 [M,32], already position-gathered and including
        any YaRN multiplier. x/output BF16; prefix is unchanged. In-place
        out=x is supported. Partially overlapping views are forbidden.
        """
        m, h, d = self._shape(x)
        self._trig(cos, sin, m)
        if cos is None:
            raise ValueError("RoPE requires cos/sin")
        out = torch.empty_like(x) if out is None else out
        self._check(out, torch.bfloat16, x.shape, "out")
        if overlaps(x, out) and x.data_ptr() != out.data_ptr():
            raise ValueError("partial in-place alias")
        if overlaps(out, cos) or overlaps(out, sin):
            raise ValueError("out aliases trig")
        if m * h:
            self._enqueue(
                (x, cos, sin, out, 0, self.tables, m * h, h, d, 0, inverse), self._run
            )
        return out

    def gather_cos_sin(self, cos_cache, sin_cache, positions, *, slots=None, out=None):
        """Device positions -> compact FP32 RoPE rows, validity and safe slots.

        Invalid positions produce cos1/sin0/valid0. Optional input slots are
        copied with those invalid positions replaced by -1; negative slots at
        valid positions are preserved. Cache writers still check slot bounds.
        """
        self._check(cos_cache, torch.float32, name="cos_cache")
        if cos_cache.ndim != 2 or cos_cache.shape[1] != 32:
            raise ValueError("cache must be [L,32]")
        self._check(sin_cache, torch.float32, cos_cache.shape, "sin_cache")
        self._check(positions, torch.int64, name="positions")
        if positions.ndim != 1:
            raise ValueError("positions must be [T]")
        rows = positions.numel()
        if slots is not None:
            self._check(slots, torch.int64, (rows,), "slots")
        if out is None:
            out = RopeTables(
                torch.empty((rows, 32), device=self.device, dtype=torch.float32),
                torch.empty((rows, 32), device=self.device, dtype=torch.float32),
                torch.empty((rows,), device=self.device, dtype=torch.int32),
                torch.empty((rows,), device=self.device, dtype=torch.int64)
                if slots is not None
                else None,
            )
        if not isinstance(out, RopeTables):
            raise ValueError("out must be RopeTables")
        self._check(out.cos, torch.float32, (rows, 32), "cos_out")
        self._check(out.sin, torch.float32, (rows, 32), "sin_out")
        self._check(out.valid, torch.int32, (rows,), "valid_out")
        if slots is not None:
            self._check(out.slots, torch.int64, (rows,), "masked_slots_out")
        elif out.slots is not None:
            raise ValueError("masked slots output requires input slots")
        written = tuple(x for x in out if x is not None)
        for i, dst in enumerate(written):
            for src in (cos_cache, sin_cache, positions, slots) + written[:i]:
                if overlaps(dst, src):
                    raise ValueError("RoPE cache gather output aliases input/output")
        # Load the new symbol only when requested. Old libraries retain their
        # original entry ABIs and fail here with an actionable rebuild message.
        if not hasattr(self, "_gather_trig"):
            try:
                fn = self._library.dsv41_rope_cache_gather_launch
            except AttributeError:
                raise RuntimeError(
                    "rebuild position_quant for gather_cos_sin support"
                ) from None
            fn.argtypes = (
                [C.c_void_p, C.c_uint32] + [C.c_void_p] * 8 + [C.c_int64, C.c_int64]
            )
            fn.restype = None
            self._gather_trig = fn
        if rows:
            self._enqueue(
                (
                    cos_cache,
                    sin_cache,
                    positions,
                    slots if slots is not None else 0,
                    out.cos,
                    out.sin,
                    out.valid,
                    out.slots if out.slots is not None else 0,
                    rows,
                    cos_cache.shape[0],
                ),
                self._gather_trig,
            )
        return out

    def _quantize(self, x, cos, sin, query, out, scale_out):
        m, h, d = self._shape(x)
        if d != 128 or (query and (x.ndim != 3 or h != 32)) or (not query and h != 1):
            raise ValueError("Q requires [M,32,128]; K requires [M,128] or [M,1,128]")
        self._trig(cos, sin, m)
        shape = x.shape[:-1]
        dtype = torch.float16 if query else torch.float32
        out = torch.empty_like(x, dtype=torch.int8) if out is None else out
        scale_out = (
            torch.empty(shape, dtype=dtype, device=self.device)
            if scale_out is None
            else scale_out
        )
        self._check(out, torch.int8, x.shape, "out")
        self._check(scale_out, dtype, shape, "scale_out")
        for dst in (out, scale_out):
            for src in (x, cos, sin):
                if overlaps(dst, src):
                    raise ValueError("quantization output aliases input")
        if overlaps(out, scale_out):
            raise ValueError("quantized outputs overlap")
        if m * h:
            self._enqueue(
                (
                    x,
                    cos if cos is not None else 0,
                    sin if sin is not None else 0,
                    out,
                    scale_out,
                    self.tables,
                    m * h,
                    h,
                    d,
                    1 if query else 2,
                    False,
                ),
                self._run,
            )
        return out, scale_out

    def quantize_query(self, x, *, cos=None, sin=None, out=None, scale_out=None):
        """Perhead Q INT8 using rounded FP16 scale (floor2^-24), RNE[-127,127].

        Optional RoPE is fused, with a BF16 rounding before quantization.
        """
        return self._quantize(x, cos, sin, True, out, scale_out)

    def quantize_key(self, x, *, cos=None, sin=None, out=None, scale_out=None):
        """K uses FP32 dynamic-quant scale; cache publication converts to FP16.

        Zero rows produce zero codes/scale. Optional RoPE rounds to BF16 first.
        """
        return self._quantize(x, cos, sin, False, out, scale_out)

    def _scatter_cache(self, values, slots, cache, scales, scale_cache):
        if values.ndim == 3 and values.shape[1] == 1:
            values = values.view(values.shape[0], values.shape[-1])
        if values.ndim != 2 or values.shape[-1] not in (128, 512):
            raise ValueError("values must be [M,D], D128/512")
        m, d = values.shape
        dtype = values.dtype
        if dtype not in (torch.bfloat16, torch.int8) or (
            dtype == torch.int8 and d != 128
        ):
            raise ValueError("scatter supports BF16 D128/512 or INT8 D128")
        self._check(values, dtype, name="values")
        self._check(slots, torch.int64, (m,), "slots")
        self._check(cache, dtype, name="cache")
        if cache.ndim not in (2, 3) or cache.shape[-1] != d:
            raise ValueError("cache must be dense [capacity,D] or [pages,page_size,D]")
        capacity = cache.numel() // d
        if scales is not None:
            if scales.ndim == 2 and scales.shape[1] == 1:
                scales = scales.view(m)
            self._check(scales, torch.float32, (m,), "scales")
            self._check(scale_cache, torch.float16, cache.shape[:-1], "scale_cache")
        elif scale_cache is not None:
            raise ValueError("scale_cache requires scales")
        for dst in (cache, scale_cache):
            for src in (values, slots, scales):
                if overlaps(dst, src):
                    raise ValueError("cache aliases scatter input")
        if overlaps(cache, scale_cache):
            raise ValueError("cache buffers overlap")
        if m:
            self._enqueue(
                (
                    values,
                    scales if scales is not None else 0,
                    slots,
                    cache,
                    scale_cache if scale_cache is not None else 0,
                    m,
                    capacity,
                    d,
                    0 if dtype == torch.int8 else 1,
                ),
                self._scatter,
            )
        return cache

    def scatter_bf16(self, values, slots, cache):
        """BF16 row scatter. INT64 slots are flat physical cache rows.

        Negative/out-of-range slots skip; duplicates are deterministic last-wins.
        Destination-owned cache lines prevent neighboring FP16-scale races.
        """
        self._check(values, torch.bfloat16, name="values")
        return self._scatter_cache(values, slots, cache, None, None)

    def scatter_index(self, codes, scales, slots, key_cache, scale_cache):
        """Publish INT8 K and FP32->FP16 scales to dense paged caches."""
        self._check(codes, torch.int8, name="codes")
        return self._scatter_cache(codes, slots, key_cache, scales, scale_cache)
