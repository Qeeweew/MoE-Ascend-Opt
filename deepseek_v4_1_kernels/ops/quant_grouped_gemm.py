"""Thin tensor interface to the linked C++ quantized grouped GEMM."""

from __future__ import annotations

_FIELDS = (
    "K",
    "N",
    "BM",
    "BN",
    "PACK_N",
    "PANEL_K",
    "STEP_K",
    "CK",
    "MICRO_K",
    "MICRO_K_MXFP4",
)


def geometry(k, n, *, block_m=16):
    """Inspect C++ runtime tiling against the compiled tile resource budgets."""
    from deepseek_v4_1_kernels.runtime.native import load_library

    return dict(zip(_FIELDS, load_library().quant_gmm_geometry(k, n, block_m)))


def select_geometry(k, n, *, rows, mean, bound, cores):
    from deepseek_v4_1_kernels.runtime.native import load_library

    bm = load_library().quant_gmm_select(k, n, rows, mean, bound, cores)
    return geometry(k, n, block_m=bm)


def mxfp4_fp16_scales_enabled():
    """Whether this library includes optional FP16-scale MXFP4 reference kernels."""
    from deepseek_v4_1_kernels.runtime.native import load_library

    return load_library().quant_gmm_mxfp4_fp16_scales()


class _Bound:
    kernel_names = ("quant_grouped_gemm",)

    def __init__(self, bound, params):
        self._bound, self.params = bound, params
        self.workspace, self.block_m = bound.workspace(), bound.block_m()

    def __call__(self):
        self._bound.run()


class NativeGroupedGemm:
    """FP16 A/C, FP32 accumulation; C++ owns tiling, validation and stream scratch.

    block_m=0 selects tiling from caller-known row bounds. Keep each bound call
    alive for its entire Graph lifetime, and warm it on the capture stream.
    MXFP4 scales use startup-packed uint8 interleaved FP16 high bytes,
    with sign-tagged subnormals. FP16 S/2 requires a reference build. Signed INT4
    retains arbitrary FP16 scales.
    """

    def __init__(
        self,
        k,
        n,
        *,
        experts,
        weight_format="mxfp4",
        metadata=True,
        device=None,
        runtime=None,
        block_m=0,
    ):
        import torch

        from deepseek_v4_1_kernels.runtime.native import load_library, npu_device

        if weight_format not in ("mxfp4", "int4") or experts < 1:
            raise ValueError("positive experts and mxfp4/int4 format required")
        load_library()
        self.device = npu_device(device or f"npu:{torch.npu.current_device()}")
        self._op = torch.classes.dsv41.QuantGemm(
            k, n, block_m, self.device.index, bool(metadata), weight_format == "int4"
        )
        self.k, self.n, self.experts = k, n, experts
        self.uses_metadata, self.weight_format = bool(metadata), weight_format
        self.runtime, self.adaptive = runtime, block_m == 0
        self.params = geometry(k, n, block_m=block_m or 16)
        self.cores = self._op.cores()

    def geometry_for_rows(self, rows, active):
        bm = self._op.select_bm(rows, rows / active if active else 0.0, rows)
        return geometry(self.k, self.n, block_m=bm)

    def geometry_for_counts(self, counts):
        rows, active = sum(counts), sum(v > 0 for v in counts)
        bm = self._op.select_bm(
            rows, rows / active if active else 0.0, max(counts, default=0)
        )
        return geometry(self.k, self.n, block_m=bm)

    def bind(
        self,
        x,
        packed,
        scales,
        routing,
        *,
        out,
        max_expert_rows=None,
        mean_expert_rows=None,
        workspace=None,
    ):
        if packed.shape[0] != self.experts:
            raise ValueError("expert count differs from the operator")
        bound = x.shape[0] if max_expert_rows is None else max_expert_rows
        mean = (
            x.shape[0] / self.experts if mean_expert_rows is None else mean_expert_rows
        )
        call = self._op.bind(x, packed, scales, routing, out, mean, bound, workspace)
        return _Bound(call, geometry(self.k, self.n, block_m=call.block_m()))

    def __call__(self, x, packed, scales, routing, *, out=None, **bounds):
        out = x.new_empty((x.shape[0], self.n)) if out is None else out
        self.bind(x, packed, scales, routing, out=out, **bounds)()
        return out
